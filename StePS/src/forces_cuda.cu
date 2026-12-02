/********************************************************************************/
/*  StePS - STEreographically Projected cosmological Simulations                */
/*    Copyright (C) 2017-2026 Gabor Racz, Balazs Pal, Viola Varga               */
/*                                                                              */
/*    This program is free software; you can redistribute it and/or modify      */
/*    it under the terms of the GNU General Public License as published by      */
/*    the Free Software Foundation; either version 2 of the License, or         */
/*    (at your option) any later version.                                       */
/*                                                                              */
/*    This program is distributed in the hope that it will be useful,           */
/*    but WITHOUT ANY WARRANTY; without even the implied warranty of            */
/*    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the             */
/*    GNU General Public License for more details.                              */
/********************************************************************************/

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <omp.h>
#include <time.h>
#include <vector>
#include <algorithm>
#include <cstdint>
#include <parallel/algorithm>   /* __gnu_parallel::sort (OpenMP parallel sort) */
#include "mpi.h"
#include "global_variables.h"
#ifdef PERIODIC
// Compile only the shared interpolation code here so CUDA can inline it.
#define T3_EWALD_INTERPOLATION_ONLY
#include "ewald_space.cc"
#undef T3_EWALD_INTERPOLATION_ONLY
#endif
#include "cuda_runtime.h"
#include "device_launch_parameters.h"

#define BLOCKSIZE 256
#ifndef POINCARE_DODECAHEDRAL
#define DIRECT_BLOCKSIZE 128

static int force_grid_size(int count, int block_size)
{
    return count > 0 ? std::min(1 + (count - 1) / block_size, 65535) : 1;
}
#endif

extern int e[2202][4];
extern REAL w[3];
extern int N, el;

#if defined(USE_BH) && !defined(POINCARE_DODECAHEDRAL)
cudaError_t forces_bh_cuda(REAL* x, REAL* F, int n_GPU, int ID_min, int ID_max);
#endif

#ifdef POINCARE_DODECAHEDRAL
/* pds_group.h provides the static PDS_I_STAR[120][4] array and pds_init().
 * Each translation unit that includes this header gets its own copy; call
 * pds_init() before use to fill it via BFS. */
#include "pds_group.h"
#endif

#if !defined(PERIODIC) && !defined(PERIODIC_Z) && !defined(POINCARE_DODECAHEDRAL)
// R^3 topology.
cudaError_t forces_cuda(REAL*x, REAL*F, int n_GPU, int ID_min, int ID_max);
#elif defined(PERIODIC)
// T^3 topology.
int ewald_space(REAL R, int ewald_index[2102][4]);
cudaError_t forces_periodic_cuda(REAL*x, REAL*F, int n_GPU, int ID_min, int ID_max);
#elif defined(PERIODIC_Z)
// S^1 x R^2 topology.
cudaError_t forces_periodic_z_cuda(REAL*x, REAL*F, int n_GPU, int ID_min, int ID_max);

__device__ REAL cuda_linear_interpolation(REAL X, REAL X1, REAL Y1, REAL X2, REAL Y2)
{

    //helper function for linear interpolation
	//         Y2
	//       / |
	//      ?  |
	//    / |  |
	//  Y1  |  |
	//  |   |  |
	//--X1--X--X2
	REAL A=(Y2-Y1)/(X2-X1);
	REAL B=Y1-A*X1;
	return A*X+B;
}


//Function to interpolate a force for a given r, based on the values stored in the force table
__device__ REAL get_cylindrical_force_correction(REAL r, REAL R, const REAL *FORCE_TABLE, int TABLE_SIZE)
{
	//only linear interpolation is on GPUs, because it is faster than the CPU version
    REAL step = R / (REAL) TABLE_SIZE;
    int i = (int) floor(r / R * (TABLE_SIZE - 1)); 
    REAL correction = FORCE_TABLE[TABLE_SIZE - 1];
	if (i < TABLE_SIZE - 1)
	{
		correction = cuda_linear_interpolation(r, step * i, FORCE_TABLE[i], step * (i + 1), FORCE_TABLE[i + 1]);
	}
    return correction;
}
#endif

#if !defined(PERIODIC) && !defined(PERIODIC_Z) && !defined(POINCARE_DODECAHEDRAL)
//In R^3 topology we simply call the forces_cuda or forces_bh_cuda function to calculate the forces on GPUs
void forces(REAL*x, REAL*F, int ID_min, int ID_max)
{
	#if defined(USE_BH)
	if (forces_bh_cuda(x, F, n_GPU, ID_min, ID_max) != cudaSuccess)
		MPI_Abort(MPI_COMM_WORLD, 1);
	#else
	    forces_cuda(x, F, n_GPU, ID_min, ID_max);
	#endif
	return;
}
#endif

#ifdef PERIODIC
__device__ void ewald_interpolate_cuda(int Ngrid, REAL L, const REAL *table, const REAL dx, const REAL dy, const REAL dz, REAL D[3])
{
    t3_ewald_interpolate(Ngrid, L, table, dx, dy, dz, D, EWALD_INTERPOLATION_ORDER);
}

void forces_periodic(REAL*x, REAL*F, int ID_min, int ID_max)
{
	#ifdef USE_BH
	if (forces_bh_cuda(x, F, n_GPU, ID_min, ID_max) != cudaSuccess)
		MPI_Abort(MPI_COMM_WORLD, 1);
	#else
	forces_periodic_cuda(x, F, n_GPU, ID_min, ID_max);
	#endif
	return;
}
#endif

#ifdef PERIODIC_Z
// In S^1xR^2 topology, the Ewald interpolation is done on the GPU, so we need to define the interpolation functions here
// The interpolation is 2D, so we need separate functions compared to the T^3 case.
__device__ static inline size_t lut2D_offset_cuda(int Nrho, int Nz, int ir, int iz, int comp)
{
    return ((size_t)ir * (size_t)Nz + (size_t)iz) * 2u + (size_t)comp;
}

__device__ __forceinline__ int wrap(int i, int Nz)
{
    int r = i % Nz;
    return (r < 0) ? (r + Nz) : r;
}

__device__ void ngp_interp_S1R2ewald_D_cuda(const REAL* T, const int Nrho, const int Nz, const REAL rho_max, const REAL Lz, const REAL rho, const REAL z, REAL D_rhoz[2])
{
	// Nearest Grid Point interpolation in S^1 x R^2 cylindrical periodic topology for Ewald force correction table
    // Clamp rho into [0, rho_max]
	REAL rho_clamped = rho;
    if (rho < (REAL)0) rho_clamped = (REAL)0;
    if (rho > rho_max) rho_clamped = rho_max;

    const REAL half = (REAL)0.5 * Lz;

    // Grid spacings
    const REAL drho = rho_max / (REAL)max(1, Nrho - 1);
    const REAL dz   = Lz      / (REAL)Nz;

    // Continuous indices using same cell-center convention as CIC/TSC
    const REAL ur = (drho > (REAL)0) ? (rho_clamped / drho) : (REAL)0;
    const REAL uz = (z + half) / dz - (REAL)0.5;

    // NGP = nearest integer index
    int ir = (int)floor(ur + (REAL)0.5);
    int iz = (int)floor(uz + (REAL)0.5);

    // rho index clamped
    if (ir < 0)          ir = 0;
    if (ir > Nrho - 1)   ir = Nrho - 1;

    // z index wrapped periodically
	iz = wrap(iz, Nz);

    // Compute base offset only once: ((ir*Nz) * 2)
    const size_t base = (size_t)ir * (size_t)Nz * 2u + (size_t)iz * 2u;

    // Load the two components directly
    D_rhoz[0] = T[base + 0];
    D_rhoz[1] = T[base + 1];
}

__device__ void cic_interp_S1R2ewald_D_cuda(const REAL* __restrict T,  const int Nrho, const int Nz, const REAL rho_max, const REAL Lz, const REAL rho, REAL z, REAL D_rhoz[2])
{
    // Bilinear CIC interpolation on (rho,z) grid with z periodic.
	REAL ur;
	REAL drho = rho_max / (REAL)max(1, Nrho-1);
    if (rho < (REAL)0)
	{
		// Clamping rho: rho = (REAL)0;
		ur=0;
	}
    else if (rho > rho_max)
	{
		// Clamping rho: rho = rho_max;
		ur = (REAL)(Nrho - 1);
	}
	else
	{
		ur = rho / drho;
	}
    int  ir0 = (int)floor(ur);
    REAL half = (REAL)0.5 * Lz; //half box length

    
    REAL dz   = Lz / (REAL)Nz;

    REAL fr  = ur - (REAL)ir0;
    if(ir0 < 0)
    {
        ir0 = 0;
        fr = 0;
    }
    if (ir0 > Nrho-2)
    {
        ir0 = max(0, Nrho-2);
        fr = (REAL)1;
    }
    int ir1 = ir0 + 1;

    REAL uz = (z + half) / dz - (REAL)0.5;
    int  iz0 = (int)floor(uz);
    REAL fz  = uz - (REAL)iz0;
    // wrap indices in z direction
    iz0 = wrap(iz0, Nz);
    const int iz1 = wrap(iz0 + 1, Nz);

    // weights
    REAL w00 = (REAL)1 - fr;
    w00 *= ((REAL)1 - fz);
    REAL w10 = fr;
    w10 *= ((REAL)1 - fz);
    REAL w01 = (REAL)1 - fr;
    w01 *= fz;
    REAL w11 = fr * fz;

    auto get = [&](int ir, int iz, int c) -> REAL {return T[lut2D_offset_cuda(Nrho, Nz, ir, iz, c)];};

    D_rhoz[0] = w00*get(ir0,iz0,0) + w10*get(ir1,iz0,0) + w01*get(ir0,iz1,0) + w11*get(ir1,iz1,0);
    D_rhoz[1] = w00*get(ir0,iz0,1) + w10*get(ir1,iz0,1) + w01*get(ir0,iz1,1) + w11*get(ir1,iz1,1);
}

__device__ void tsc_interp_S1R2ewald_D_cuda(const REAL* __restrict T, const int Nrho, const int Nz, const REAL rho_max, const REAL Lz, const REAL rho, const REAL z, REAL D_rhoz[2])
{
    // Triangular Shaped Cloud (TSC) interpolation on (rho,z) grid with z periodic.

    REAL ur;
	const REAL drho = rho_max / (REAL)max(1, Nrho - 1);
	// Continuous indices in rho
    if (rho < (REAL)0)
	{
		// Clamping rho: rho = (REAL)0;
		ur = (REAL)0;
	}
    else if(rho > rho_max)
	{
		// Clamping rho: rho = rho_max;
		ur = (REAL)(Nrho - 1);
	}
	else
	{
		ur = rho / drho;
	}

    const REAL half = (REAL)0.5 * Lz; //half box length
    const REAL dz   = Lz / (REAL)Nz;

    // Continuous indices in z
    const REAL uz = (z + half) / dz - (REAL)0.5; // centers, same convention as CIC

    // Centers (nearest grid points)
    const int jr = (int)floor(ur + (REAL)0.5);
    const int jz = (int)floor(uz + (REAL)0.5);

    // Fractional offsets relative to centers in [-0.5, 0.5)
    const REAL sr = ur - (REAL)jr;
    const REAL sz = uz - (REAL)jz;

    // 1D TSC weights in rho (left=jr-1, center=jr, right=jr+1)
    // These formulas assume sr in [-0.5, 0.5). They sum to 1.
    const REAL wrm = (REAL)0.5 * ((REAL)0.5 - sr) * ((REAL)0.5 - sr); // jr-1
    const REAL wrc = (REAL)0.75 - sr * sr;                             // jr
    const REAL wrp = (REAL)0.5 * ((REAL)0.5 + sr) * ((REAL)0.5 + sr);  // jr+1

    // 1D TSC weights in z (left=jz-1, center=jz, right=jz+1)
    // These formulas assume sz in [-0.5, 0.5). They sum to 1.
    const REAL wzm = (REAL)0.5 * ((REAL)0.5 - sz) * ((REAL)0.5 - sz);
    const REAL wzc = (REAL)0.75 - sz * sz;
    const REAL wzp = (REAL)0.5 * ((REAL)0.5 + sz) * ((REAL)0.5 + sz);

    // Neighbor indices (rho: clamped, z: wrapped)
    int ir0 = jr - 1;
    if (ir0 < 0)
    {
        ir0 = 0;
    }
    int ir1 = jr;
    if(ir1 < 0)
    {
        ir1 = 0;
    }
    if(ir1 > Nrho - 1)
    {
        ir1 = Nrho - 1;
    }
    int ir2 = jr + 1;
    if(ir2 > Nrho - 1)
    {
        ir2 = Nrho - 1;
    }

    const int iz0 = wrap(jz - 1, Nz);
    const int iz1 = wrap(jz, Nz);
    const int iz2 = wrap(jz + 1, Nz);

    
    // Precompute row bases: ((ir * Nz) * 2)
    const size_t base_ir0 = (size_t)ir0 * (size_t)Nz * 2u;
    const size_t base_ir1 = (size_t)ir1 * (size_t)Nz * 2u;
    const size_t base_ir2 = (size_t)ir2 * (size_t)Nz * 2u;

    // Precompute column offsets: (iz * 2)
    const size_t col_iz0 = (size_t)iz0 * 2u;
    const size_t col_iz1 = (size_t)iz1 * 2u;
    const size_t col_iz2 = (size_t)iz2 * 2u;

    // Row-wise z weights
    const REAL wz_row0 = wzm;
    const REAL wz_row1 = wzc;
    const REAL wz_row2 = wzp;

    D_rhoz[0] = (REAL)0.0;
    D_rhoz[1] = (REAL)0.0;

    // Accumulate D_rho and D_z over 3x3 stencil
    // Unrolling the loops for performance
    // I used the definition of lut2D_offset/lut2D_offset_cuda to compute the offsets directly. If that changes, this code must be updated accordingly.
    // Row iz0
    {
        const REAL wz = wz_row0;
        const REAL wr0 = wrm * wz, wr1 = wrc * wz, wr2 = wrp * wz;

        const size_t off00 = base_ir0 + col_iz0;
        const size_t off10 = base_ir1 + col_iz0;
        const size_t off20 = base_ir2 + col_iz0;

        D_rhoz[0] += wr0 * T[off00 + 0] + wr1 * T[off10 + 0] + wr2 * T[off20 + 0];
        D_rhoz[1] += wr0 * T[off00 + 1] + wr1 * T[off10 + 1] + wr2 * T[off20 + 1];
    }

    // Row iz1
    {
        const REAL wz = wz_row1;
        const REAL wr0 = wrm * wz, wr1 = wrc * wz, wr2 = wrp * wz;

        const size_t off01 = base_ir0 + col_iz1;
        const size_t off11 = base_ir1 + col_iz1;
        const size_t off21 = base_ir2 + col_iz1;

        D_rhoz[0] += wr0 * T[off01 + 0] + wr1 * T[off11 + 0] + wr2 * T[off21 + 0];
        D_rhoz[1] += wr0 * T[off01 + 1] + wr1 * T[off11 + 1] + wr2 * T[off21 + 1];
    }

    // Row iz2
    {
        const REAL wz = wz_row2;
        const REAL wr0 = wrm * wz, wr1 = wrc * wz, wr2 = wrp * wz;

        const size_t off02 = base_ir0 + col_iz2;
        const size_t off12 = base_ir1 + col_iz2;
        const size_t off22 = base_ir2 + col_iz2;

        D_rhoz[0] += wr0 * T[off02 + 0] + wr1 * T[off12 + 0] + wr2 * T[off22 + 0];
        D_rhoz[1] += wr0 * T[off02 + 1] + wr1 * T[off12 + 1] + wr2 * T[off22 + 1];
    }
}

__device__ void ewald_interpolate_D_cuda( const REAL* table, const int Nrho, const int Nz, const REAL rho_max, const REAL Lz, const REAL dx, const REAL dy, const REAL dz, REAL D[3])
{
	// This CUDA kernel calculates the force correction vector (per unit G*m_i*m_j) using the table stored in table for S^1 x R^2 cylindrical periodic topology
	// Inputs:
	//    * table    :  Ewald force correction table
	//    * Nrho     :  Number of radial grid points in the table
	//    * Nz       :  Number of axial grid points in the table
	//    * rho_max  :  Maximum radial distance in the table
	//    * Lz       :  Axial box size
	//    * dx,dy,dz :  Relative particle position
	// Outputs:
	//    * D :  Output force correction vector components
    REAL rho = sqrt(dx*dx + dy*dy); //radial distance

    REAL D_rhoz[2];
    #if EWALD_INTERPOLATION_ORDER == 0
		//NGP interpolation
		ngp_interp_S1R2ewald_D_cuda(table, Nrho, Nz, rho_max, Lz, rho, dz, D_rhoz);
    #elif EWALD_INTERPOLATION_ORDER == 2
		//CIC interpolation
        cic_interp_S1R2ewald_D_cuda(table, Nrho, Nz, rho_max, Lz, rho, dz, D_rhoz);
    #elif EWALD_INTERPOLATION_ORDER == 4
		//TSC interpolation
        tsc_interp_S1R2ewald_D_cuda(table, Nrho, Nz, rho_max, Lz, rho, dz, D_rhoz);
    #else
        //This should not happen, fallback to TSC
        tsc_interp_S1R2ewald_D_cuda(table, Nrho, Nz, rho_max, Lz, rho, dz, D_rhoz);
    #endif

    // cylindrical -> Cartesian
    REAL ex = (rho > 0) ? dx/rho : (REAL)0;
    REAL ey = (rho > 0) ? dy/rho : (REAL)0;
    D[0] = 	D_rhoz[0] * ex;
    D[1] = D_rhoz[0] * ey;
    D[2] = D_rhoz[1]; // D[2] ("z component") already axial
}

void forces_periodic_z(REAL*x, REAL*F, int ID_min, int ID_max)
{
	#ifdef USE_BH
	if (forces_bh_cuda(x, F, n_GPU, ID_min, ID_max) != cudaSuccess)
		MPI_Abort(MPI_COMM_WORLD, 1);
	#else
    forces_periodic_z_cuda(x, F, n_GPU, ID_min, ID_max);
	#endif
    return;
}
#endif

void recalculate_softening();

__device__ REAL force_softening_cuda(REAL r, REAL beta)
{

    //This CUDA kernel calculates the softened force coefficient between two particles
	//Input:
	//    * r - distance between the two particles
	//    * beta - softening length
	//Output:
	//    * wij - softened force coefficient (1/r^3 for non-softened force)
	// Compile with -DGRAVITYSOFTENINGC2 to use C2-Wendland softening.
    // Otherwise the usual cubic spline softening is used.
	
	const REAL r2 = r * r;
    const REAL r3 = r2 * r;

    if (r >= beta)
    {
        return (REAL)1.0 / r3;
    }

#ifdef GRAVITYSOFTENINGC2

    //C2-Wendland softening.
    //wij = [21 u^5 - 90 u^4 + 140 u^3 - 84 u^2 + 14] / beta^3
    //with u = r / beta.

    const REAL inv_beta = (REAL)1.0 / beta;
    const REAL inv_beta2 = inv_beta * inv_beta;
    const REAL inv_beta3 = inv_beta2 * inv_beta;

    const REAL u = r * inv_beta;
    const REAL u2 = u * u;

    const REAL poly =
        ((((REAL)21.0 * u - (REAL)90.0) * u + (REAL)140.0) * u - (REAL)84.0) * u2
        + (REAL)14.0;

    return poly * inv_beta3;

#else

    //Cubic spline softening.

    const REAL half_beta = beta * (REAL)0.5;

    const REAL beta2 = beta * beta;
    const REAL beta3 = beta2 * beta;
    const REAL beta4 = beta2 * beta2;
    const REAL beta5 = beta4 * beta;
    const REAL beta6 = beta3 * beta3;

    if (r > half_beta)
    {
        const REAL inv_r3 = (REAL)1.0 / r3;

        const REAL C0 = (REAL)(-32.0) / ((REAL)3.0 * beta6);
        const REAL C1 = (REAL)(38.4)  / beta5;
        const REAL C2 = (REAL)(-48.0) / beta4;
        const REAL C3 = (REAL)(64.0)  / ((REAL)3.0 * beta3);
        const REAL C4 = (REAL)(-1.0 / 15.0);

        return C0 * r3 + C1 * r2 + C2 * r + C3 + C4 * inv_r3;
    }
    else
    {
        const REAL C0 = (REAL)(32.0) / beta6;
        const REAL C1 = (REAL)(-38.4) / beta5;
        const REAL C2 = (REAL)(32.0 / 3.0) / beta3;

        return C0 * r3 + C1 * r2 + C2;
    }

#endif
}

#if defined(USE_BH) && !defined(POINCARE_DODECAHEDRAL)
// Barnes-Hut tree force calculation in locally Euclidean (R^3, T^3, or S^1 x R^2) spaces. The tree is built on the CPU and traversed on the GPU.

// DFS nodes use escape indices for stackless GPU traversal. Sorted ranges
// also allow exact interactions within coincident Morton cells.
struct EuclideanBHNode {
    REAL com[3], mass, size;
    int begin, end, escape;
};
struct EuclideanBHKey {
    uint64_t code;
    int particle;
};

static uint64_t bh_spread_bits(uint64_t v)
{
    v &= 0x1fffffULL;
    v = (v | v << 32) & 0x1f00000000ffffULL;
    v = (v | v << 16) & 0x1f0000ff0000ffULL;
    v = (v | v << 8) & 0x100f00f00f00f00fULL;
    v = (v | v << 4) & 0x10c30c30c30c30c3ULL;
    return (v | v << 2) & 0x1249249249249249ULL;
}

struct BHAggregate { double mass, x, y, z; };

static BHAggregate bh_build_tree(const std::vector<EuclideanBHKey>& keys, int begin, int end, int level, REAL size, const REAL* coords, std::vector<EuclideanBHNode>& tree)
{
    const int index = (int)tree.size();
    tree.push_back(EuclideanBHNode());
    BHAggregate sum = {0, 0, 0, 0};
    if (end - begin == 1 || level == 21) {
        for (int j = begin; j < end; ++j) {
            int p = keys[j].particle;
            double m = M[p];
            sum.mass += m;
            sum.x += m * coords[3*p];
            sum.y += m * coords[3*p+1];
            sum.z += m * coords[3*p+2];
        }
    } else {
        const int shift = 3 * (20 - level);
        for (int first = begin; first < end;) {
            int last = first + 1;
            const uint64_t octant = (keys[first].code >> shift) & 7;
            while (last < end && ((keys[last].code >> shift) & 7) == octant) ++last;
            BHAggregate child = bh_build_tree(keys, first, last, level+1, size*(REAL)0.5, coords, tree);
            sum.mass += child.mass; sum.x += child.x; sum.y += child.y; sum.z += child.z;
            first = last;
        }
    }
    EuclideanBHNode node;
    node.mass = (REAL)sum.mass;
    node.com[0] = sum.mass ? (REAL)(sum.x/sum.mass) : 0;
    node.com[1] = sum.mass ? (REAL)(sum.y/sum.mass) : 0;
    node.com[2] = sum.mass ? (REAL)(sum.z/sum.mass) : 0;
    node.size = size;
    node.begin = begin; node.end = end; node.escape = (int)tree.size();
    tree[index] = node;
    return sum;
}

__global__ void EuclideanBHKernel(const EuclideanBHNode* tree, int nnodes, const EuclideanBHKey* keys, const REAL* coords, const REAL* masses, const REAL* soft, REAL* out, int start, int count, REAL theta, REAL min_mass, REAL particle_radius, REAL box, int periodic, const REAL* table, int grid1, int grid2, REAL radial_extent, int image_max, REAL image_cut)
{
    for (int local = blockIdx.x * blockDim.x + threadIdx.x; local < count; local += blockDim.x * gridDim.x)
    {
        int i = start + local;
        REAL force[3] = {0, 0, 0};
        int first_image = 0, last_image = 0;
#if defined(PERIODIC_Z) && defined(PERIODIC_Z_NOLOOKUP)
        if (periodic >= 2) { first_image = -image_max; last_image = image_max; }
#endif
        for (int image = first_image; image <= last_image; ++image) {
            for (int n = 0; n < nnodes;) {
                EuclideanBHNode node = tree[n];
                if (node.mass == 0) { n = node.escape; continue; }
                REAL dx = node.com[0] - coords[3*i];
                REAL dy = node.com[1] - coords[3*i+1];
                REAL dz = node.com[2] - coords[3*i+2] - image*box;
#if defined(PERIODIC)
                if (fabs(dx) > box*(REAL)0.5) dx -= copysign(box, dx);
                if (fabs(dy) > box*(REAL)0.5) dy -= copysign(box, dy);
                if (fabs(dz) > box*(REAL)0.5) dz -= copysign(box, dz);
#elif defined(PERIODIC_Z)
                if (periodic < 2
                    #ifndef PERIODIC_Z_NOLOOKUP
                    || periodic >= 2
                    #endif
                   ) {
                    if (fabs(dz) > box*(REAL)0.5) dz -= copysign(box, dz);
                }
#endif
                REAL dist = sqrt(dx*dx + dy*dy + dz*dz);
                bool leaf = node.escape == n+1;
                if (!leaf && !(node.size < theta*dist)) { ++n; continue; }
                if (leaf){
                    for (int j = node.begin; j < node.end; ++j) {
                        int p = keys[j].particle;
                        if (p == i || masses[p] == 0) continue;
                        REAL px = coords[3*p] - coords[3*i];
                        REAL py = coords[3*p+1] - coords[3*i+1];
                        REAL pz = coords[3*p+2] - coords[3*i+2] - image*box;
#if defined(PERIODIC)
                        if (fabs(px) > box*(REAL)0.5) px -= copysign(box, px);
                        if (fabs(py) > box*(REAL)0.5) py -= copysign(box, py);
                        if (fabs(pz) > box*(REAL)0.5) pz -= copysign(box, pz);
#elif defined(PERIODIC_Z)
                        if (periodic < 2
                            #ifndef PERIODIC_Z_NOLOOKUP
                            || periodic >= 2
                            #endif
                           ) {
                            if (fabs(pz) > box*(REAL)0.5) pz -= copysign(box, pz);
                        }
#endif
#if defined(PERIODIC_Z) && defined(PERIODIC_Z_NOLOOKUP)
                        if (periodic >= 2 && fabs(pz) > image_cut) continue;
#endif
                        REAL r = sqrt(px*px + py*py + pz*pz);
                        REAL beta = cbrt(masses[p]/min_mass)*particle_radius + soft[i];
                        REAL w = force_softening_cuda(r, beta);
                        REAL D[3] = {0, 0, 0};
#if defined(PERIODIC)
                        if (periodic >= 2)
                        {
                            ewald_interpolate_cuda(grid1, box, table, px, py, pz, D);
                        }
#elif defined(PERIODIC_Z) && !defined(PERIODIC_Z_NOLOOKUP)
                        if (periodic >= 2)
                            ewald_interpolate_D_cuda(table, grid1, grid2, radial_extent, box, px, py, pz, D);
#endif
                        force[0] += masses[p]*(w*px-D[0]);
                        force[1] += masses[p]*(w*py-D[1]);
                        force[2] += masses[p]*(w*pz-D[2]);
                    }
                } else {
#if defined(PERIODIC_Z) && defined(PERIODIC_Z_NOLOOKUP)
                    if (periodic >= 2 && fabs(dz) > image_cut) { n = node.escape; continue; }
#endif
                    REAL beta = cbrt(node.mass/min_mass)*particle_radius + soft[i];
                    REAL w = force_softening_cuda(dist, beta);
                    REAL D[3] = {0, 0, 0};
#if defined(PERIODIC)
                    if (periodic >= 2)
                    {
                        ewald_interpolate_cuda(grid1, box, table, dx, dy, dz, D);
                    }
#elif defined(PERIODIC_Z) && !defined(PERIODIC_Z_NOLOOKUP)
                    if (periodic >= 2)
                        ewald_interpolate_D_cuda(table, grid1, grid2, radial_extent, box, dx, dy, dz, D);
#endif
                    force[0] += node.mass*(w*dx-D[0]);
                    force[1] += node.mass*(w*dy-D[1]);
                    force[2] += node.mass*(w*dz-D[2]);
                }
                n = node.escape;
            }
        }
        for (int k = 0; k < 3; ++k) out[3*local+k] = force[k];
    }
}

#if !defined(PERIODIC)
REAL linear_interpolation(REAL X, REAL X1, REAL Y1, REAL X2, REAL Y2);
static REAL bh_radial_correction(REAL r)
{
    const int count = RADIAL_BH_FORCE_TABLE_SIZE;
    const REAL step = Rsim / count;
    int i = (int)floor(r / step);
    if (r > Rsim || i >= count) i = count-1;
    REAL center = (i+(REAL)0.5)*step;
    if (center > r && i <= 1)
        return linear_interpolation(r, 0, 0, center, RADIAL_BH_FORCE_TABLE[i]);
    int j = center <= r ? i+1 : i-1;
    if (j >= count) { j = i; --i; }
    return linear_interpolation(r, (i+(REAL)0.5)*step, RADIAL_BH_FORCE_TABLE[i],
                                (j+(REAL)0.5)*step, RADIAL_BH_FORCE_TABLE[j]);
}
#endif

#if defined(RANDOMIZE_BH) && !defined(PERIODIC)
static void bh_rotate(REAL* v, const REAL axis[3], REAL angle)
{
    REAL c = cos(angle), s = sin(angle);
    REAL dot = axis[0]*v[0] + axis[1]*v[1] + axis[2]*v[2];
    REAL cross[3] = {axis[1]*v[2]-axis[2]*v[1], axis[2]*v[0]-axis[0]*v[2],
                     axis[0]*v[1]-axis[1]*v[0]};
    for (int k = 0; k < 3; ++k) v[k] = v[k]*c + cross[k]*s + axis[k]*dot*(1-c);
}
#endif

cudaError_t forces_bh_cuda(REAL* coords, REAL* out, int ngpu, int id_min, int id_max)
{
    const double start_time = omp_get_wtime();
    int devices = 0;
    cudaError_t status = cudaGetDeviceCount(&devices);
    if (status != cudaSuccess || ngpu <= 0 || devices < ngpu) {
        fprintf(stderr, "MPI rank %d: requested %d GPUs, available %d: %s\n",
                rank, ngpu, devices, cudaGetErrorString(status));
        ForceError = true;
        return status == cudaSuccess ? cudaErrorInvalidDevice : status;
    }
    if (N <= 0) return cudaSuccess;

    std::vector<REAL> transformed(coords, coords + 3*(size_t)N);
    REAL center[3] = {0, 0, 0}, size = 0;
#if !defined(PERIODIC)
    REAL max_radius = 0;
    for (int i = 0; i < N; ++i) {
        REAL r2 = coords[3*i]*coords[3*i] + coords[3*i+1]*coords[3*i+1];
        #ifndef PERIODIC_Z
        r2 += coords[3*i+2]*coords[3*i+2];
        #endif
        max_radius = std::max(max_radius, (REAL)sqrt(r2));
    }
#endif
#ifdef RANDOMIZE_BH
    #if !defined(PERIODIC)
    REAL axis[3] = {0, 0, 1}, angle = 0;
    #endif
    #if defined(PERIODIC) || defined(PERIODIC_Z)
    REAL shift[3] = {0, 0, 0};
    #endif
    #if defined(PERIODIC)
    for (int k = 0; k < 3; ++k) shift[k] = ((REAL)rand()/RAND_MAX-(REAL)0.5)*L;
    printf("MPI task %i: Octree force calculation started with random shift vector (%.3f %.3f %.3f).\n",
           rank, shift[0], shift[1], shift[2]);
    #elif defined(PERIODIC_Z)
    angle = ((REAL)rand()/RAND_MAX)*2*pi;
    center[0] = ((REAL)rand()/RAND_MAX-(REAL)0.5)*2*max_radius;
    center[1] = ((REAL)rand()/RAND_MAX-(REAL)0.5)*2*max_radius;
    shift[2] = ((REAL)rand()/RAND_MAX-(REAL)0.5)*L;
    printf("MPI task %i: Octree force calculation started with random shift vector (%.3f %.3f %.3f)\n\t    and rotation angle %.3f RAD around the z axis.\n",
           rank, center[0], center[1], shift[2], angle);
    #else
    for (int k = 0; k < 3; ++k) center[k] = ((REAL)rand()/RAND_MAX-(REAL)0.5)*2*max_radius;
    angle = ((REAL)rand()/RAND_MAX)*pi;
    double azimuth = ((double)rand()/RAND_MAX)*2*M_PI;
    double z = ((double)rand()/RAND_MAX)*2-1;
    double r = sqrt(1-z*z);
    axis[0] = (REAL)(r*cos(azimuth)); axis[1] = (REAL)(r*sin(azimuth)); axis[2] = (REAL)z;
    printf("MPI task %i: Octree force calculation started with random %.3f RAD rotation along the\n\t    (%.3f, %.3f, %.3f) axis vector, and with random domain center (%.3f, %.3f, %.3f).\n",
           rank, angle, axis[0], axis[1], axis[2], center[0], center[1], center[2]);
    #endif
    for (int i = 0; i < N; ++i) {
        #if !defined(PERIODIC)
        bh_rotate(&transformed[3*i], axis, angle);
        #endif
        #if defined(PERIODIC) || defined(PERIODIC_Z)
        for (int k = 0; k < 3; ++k) {
            #ifdef PERIODIC_Z
            if (k != 2) continue;
            #endif
            REAL value = transformed[3*i+k] + shift[k];
            if (value < 0) value += L;
            else if (value >= L) value -= L;
            transformed[3*i+k] = value;
        }
        #endif
    }
#endif
    if (id_max < id_min) return cudaSuccess;
#if defined(PERIODIC)
    size = L; center[0] = center[1] = center[2] = L*(REAL)0.5;
#elif defined(PERIODIC_Z)
    #ifdef RANDOMIZE_BH
    size = std::max(L, (REAL)(4*max_radius));
    #else
    size = std::max(L, (REAL)(2*max_radius));
    #endif
    center[2] = size*(REAL)0.5;
#else
    #ifdef RANDOMIZE_BH
    size = (REAL)(4.00004*max_radius);
    #else
    size = (REAL)(2.00002*max_radius);
    #endif
#endif
    if (size <= 0) size = 1;
    const double cells = 2097152.0;
    std::vector<EuclideanBHKey> keys(N);
    #pragma omp parallel for num_threads(HOST_OMP_THREADS)
    for (int i = 0; i < N; ++i) {
        uint32_t xyz[3];
        for (int k = 0; k < 3; ++k) {
            double u = ((double)transformed[3*i+k] - ((double)center[k] - (double)size*0.5))*cells/size;
            // CPU insertion puts coordinates exactly on a split plane in the lower octant.
            xyz[k] = u <= 0 ? 0 : (u >= cells ? (uint32_t)cells-1 : (uint32_t)(ceil(u)-1));
        }
        keys[i].code = bh_spread_bits(xyz[0]) | (bh_spread_bits(xyz[1]) << 1) | (bh_spread_bits(xyz[2]) << 2);
        keys[i].particle = i;
    }
    std::sort(keys.begin(), keys.end(), [](const EuclideanBHKey& a, const EuclideanBHKey& b) {
        return a.code < b.code || (a.code == b.code && a.particle < b.particle);
    });
    std::vector<EuclideanBHNode> tree;
    bh_build_tree(keys, 0, N, 0, size, transformed.data(), tree);
    double build_time = omp_get_wtime() - start_time;

    const REAL* host_table = NULL;
    size_t table_count = 0;
    int grid1 = 0, grid2 = 0, image_max = 0;
    REAL radial_extent = 0, image_cut = 0;
#ifdef PERIODIC
    if (IS_PERIODIC >= 2) {
        host_table = T3_EWALD_FORCE_TABLE; grid1 = N_EWALD_FORCE_GRID;
        table_count = 3*(size_t)grid1*grid1*grid1;
    }
#elif defined(PERIODIC_Z)
    #ifdef PERIODIC_Z_NOLOOKUP
    if (IS_PERIODIC >= 2) { image_max = ewald_max; image_cut = ewald_cut*L; }
    #else
    if (IS_PERIODIC >= 2) {
        host_table = S1R2_EWALD_FORCE_TABLE;
        grid1 = Nrho_EWALD_FORCE_GRID; grid2 = Nz_EWALD_FORCE_GRID;
        radial_extent = EWALD_LOOKUP_TABLE_RADIAL_EXTENT_FACTOR*Rsim;
        table_count = 2*(size_t)grid1*grid2;
    }
    #endif
#endif
    std::vector<cudaError_t> errors(ngpu, cudaSuccess);
    const int total = id_max-id_min+1;
    #pragma omp parallel for num_threads(ngpu) schedule(static,1)
    for (int gpu = 0; gpu < ngpu; ++gpu) {
        int begin = id_min + (int)((long long)total*gpu/ngpu);
        int count = id_min + (int)((long long)total*(gpu+1)/ngpu) - begin;
        if (!count) continue;
        EuclideanBHNode* d_tree = NULL;
        EuclideanBHKey* d_keys = NULL;
        REAL *d_coords = NULL, *d_mass = NULL, *d_soft = NULL, *d_out = NULL, *d_table = NULL;
		if(gpu == 0)
		{

			printf("MPI task %i: GPU force calculation.\n Number of GPUs: %i\n Number of OMP threads: %i\n Number of threads per GPU: %i\n", rank, ngpu, omp_get_num_threads(), force_grid_size(count, BLOCKSIZE)*BLOCKSIZE);
		}
        cudaError_t err = cudaSetDevice(gpu);
        #define BH_CUDA(call) do { if (err == cudaSuccess) err = (call); } while (0)
        BH_CUDA(cudaMalloc((void**)&d_tree, tree.size()*sizeof(*d_tree)));
        BH_CUDA(cudaMalloc((void**)&d_keys, keys.size()*sizeof(*d_keys)));
        BH_CUDA(cudaMalloc((void**)&d_coords, 3*(size_t)N*sizeof(REAL)));
        BH_CUDA(cudaMalloc((void**)&d_mass, N*sizeof(REAL)));
        BH_CUDA(cudaMalloc((void**)&d_soft, N*sizeof(REAL)));
        BH_CUDA(cudaMalloc((void**)&d_out, 3*(size_t)count*sizeof(REAL)));
        if (table_count) BH_CUDA(cudaMalloc((void**)&d_table, table_count*sizeof(REAL)));
        BH_CUDA(cudaMemcpy(d_tree, tree.data(), tree.size()*sizeof(*d_tree), cudaMemcpyHostToDevice));
        BH_CUDA(cudaMemcpy(d_keys, keys.data(), keys.size()*sizeof(*d_keys), cudaMemcpyHostToDevice));
        BH_CUDA(cudaMemcpy(d_coords, transformed.data(), 3*(size_t)N*sizeof(REAL), cudaMemcpyHostToDevice));
        BH_CUDA(cudaMemcpy(d_mass, M, N*sizeof(REAL), cudaMemcpyHostToDevice));
        BH_CUDA(cudaMemcpy(d_soft, SOFT_LENGTH, N*sizeof(REAL), cudaMemcpyHostToDevice));
        if (table_count) BH_CUDA(cudaMemcpy(d_table, host_table, table_count*sizeof(REAL), cudaMemcpyHostToDevice));
        if (err == cudaSuccess) {
            int blocks = force_grid_size(count, BLOCKSIZE);
            EuclideanBHKernel<<<blocks, BLOCKSIZE>>>(d_tree, (int)tree.size(), d_keys,
                d_coords, d_mass, d_soft, d_out, begin, count, THETA, M_min, ParticleRadi,
                L, IS_PERIODIC, d_table, grid1, grid2, radial_extent, image_max, image_cut);
            err = cudaGetLastError();
        }
        BH_CUDA(cudaDeviceSynchronize());
        BH_CUDA(cudaMemcpy(out + 3*(size_t)(begin-id_min), d_out, 3*(size_t)count*sizeof(REAL), cudaMemcpyDeviceToHost));
        #undef BH_CUDA
        if (d_tree) cudaFree(d_tree);
        if (d_keys) cudaFree(d_keys);
        if (d_coords) cudaFree(d_coords);
        if (d_mass) cudaFree(d_mass);
        if (d_soft) cudaFree(d_soft);
        if (d_out) cudaFree(d_out);
        if (d_table) cudaFree(d_table);
        errors[gpu] = err;
    }
    for (int gpu = 0; gpu < ngpu; ++gpu) {
        if (errors[gpu] != cudaSuccess) {
            fprintf(stderr, "MPI rank %d: GPU %d Barnes-Hut force failed: %s\n",
                    rank, gpu, cudaGetErrorString(errors[gpu]));
            ForceError = true;
            return errors[gpu];
        }
    }
#if !defined(PERIODIC)
    for (int i = id_min; i <= id_max; ++i) {
        REAL* f = out + 3*(size_t)(i-id_min);
        #if defined(RANDOMIZE_BH)
        bh_rotate(f, axis, -angle);
        #endif
        if (COSMOLOGY == 1) {
            REAL factor = 0;
            if (COMOVING_INTEGRATION == 1) {
                factor = mass_in_unit_sphere;
                #ifdef PERIODIC_Z
                #ifdef PERIODIC_Z_NOLOOKUP
                bool finite_cylinder = true;
                #else
                bool finite_cylinder = IS_PERIODIC < 2;
                #endif
                if (finite_cylinder) {
                    REAL r = sqrt(coords[3*i]*coords[3*i] + coords[3*i+1]*coords[3*i+1]);
                    REAL step = Rsim / RADIAL_FORCE_TABLE_SIZE;
                    int bin = (int)floor(r / Rsim * (RADIAL_FORCE_TABLE_SIZE-1));
                    REAL correction = RADIAL_FORCE_TABLE[RADIAL_FORCE_TABLE_SIZE-1];
                    if (bin < RADIAL_FORCE_TABLE_SIZE-1)
                        correction = linear_interpolation(r, step*bin, RADIAL_FORCE_TABLE[bin],
                                                          step*(bin+1), RADIAL_FORCE_TABLE[bin+1]);
                    factor *= correction;
                }
                #endif
                if (USE_RADIAL_BH_CORRECTION) {
                    REAL r2 = coords[3*i]*coords[3*i] + coords[3*i+1]*coords[3*i+1];
                    #ifndef PERIODIC_Z
                    r2 += coords[3*i+2]*coords[3*i+2];
                    #endif
                    REAL r = sqrt(r2);
                    if (r > 0) factor -= bh_radial_correction(r)/r;
                }
            } else factor = (REAL)(H0*H0*Omega_lambda);
            f[0] += factor*coords[3*i]; f[1] += factor*coords[3*i+1];
            #ifndef PERIODIC_Z
            f[2] += factor*coords[3*i+2];
            #endif
        }
    }
#endif
    printf("GPU octree force finished on MPI task %i. Wall-clock time: %.3fs [tree build %.4fs (%.0f%%)].\n",
           rank, omp_get_wtime()-start_time, build_time, 100*build_time/(omp_get_wtime()-start_time));
    return cudaSuccess;
}
#endif

#if !defined(PERIODIC) && !defined(PERIODIC_Z) && !defined(POINCARE_DODECAHEDRAL) && !defined(USE_BH)
// Direct summation for R^3 topology.
__global__ void ForceKernel(const int N, const REAL *xx, const REAL *xy, const REAL *xz, REAL *F, const REAL* M, const REAL* SOFT_LENGTH, const REAL mass_in_unit_sphere, const REAL DE, const int COSMOLOGY, const int COMOVING_INTEGRATION, int ID_min, int ID_max)
{
	REAL Fx_tmp, Fy_tmp, Fz_tmp;
	REAL r, dx, dy, dz, wij, beta_priv;
	int i, j, id;
	id = blockIdx.x * blockDim.x + threadIdx.x;
	Fx_tmp = Fy_tmp = Fz_tmp = 0.0;
	for (i = (ID_min+id); i<=ID_max; i+=blockDim.x*gridDim.x)
		{
			for (j = 0; j<N; j++)
			{
				beta_priv = (SOFT_LENGTH[i]+SOFT_LENGTH[j]);
				//calculating particle distances
				dx = (xx[j] - xx[i]);
				dy = (xy[j] - xy[i]);
				dz = (xz[j] - xz[i]);
				r = sqrt(pow(dx, 2) + pow(dy, 2) + pow(dz, 2));
				wij = M[j] * force_softening_cuda(r, beta_priv);
				Fx_tmp += wij*(dx);
				Fy_tmp += wij*(dy);
				Fz_tmp += wij*(dz);

			}
			if(COSMOLOGY == 1 && COMOVING_INTEGRATION == 1)//Adding the external force from the outside of the simulation volume, if we run non-periodic comoving cosmological simulation
			{
				Fx_tmp += mass_in_unit_sphere * xx[i];
				Fy_tmp += mass_in_unit_sphere * xy[i];
				Fz_tmp += mass_in_unit_sphere * xz[i];
			}
			else if(COSMOLOGY == 1 && COMOVING_INTEGRATION == 0)
			{
				Fx_tmp += DE * xx[i];
				Fy_tmp += DE * xy[i];
				Fz_tmp += DE * xz[i];
			}
			F[3*(i-ID_min)] += Fx_tmp;
			F[3*(i-ID_min)+1] += Fy_tmp;
			F[3*(i-ID_min)+2] += Fz_tmp;
			Fx_tmp = Fy_tmp = Fz_tmp = 0.0;

		}
}
#endif

#if defined(PERIODIC) && !defined(USE_BH)
// Direct summation for T^3 topology.
__global__ void ForceKernel_periodic(int N, const REAL *xx, const REAL *xy, const REAL *xz, REAL *F, const int IS_PERIODIC, const REAL* M, const REAL* SOFT_LENGTH, const REAL L, const REAL *EwaldTable, int NewaldGrid, int ID_min, int ID_max)
{
	// This kernel calculates forces in periodic T^3 topology
	REAL Fx_tmp, Fy_tmp, Fz_tmp;
	REAL r, dx, dy, dz, wij, beta_priv;
	REAL D[3];
	int i, j, id;
	id = blockIdx.x * blockDim.x + threadIdx.x;
	Fx_tmp = Fy_tmp = Fz_tmp = 0.0;
	if (IS_PERIODIC == 1)
	{
		// Quasi-periodic case: only the nearest image is used
		for (i = (ID_min+id); i<=ID_max; i+=blockDim.x*gridDim.x)
		{
			for (j = 0; j<N; j++)
			{
				beta_priv = (SOFT_LENGTH[i]+SOFT_LENGTH[j]);
				//calculating particle distances
				dx = (xx[j] - xx[i]);
				dy = (xy[j] - xy[i]);
				dz = (xz[j] - xz[i]);
				//in this quasi-periodic caes, we use only the nearest image
				if (fabs(dx)>0.5*L)
					dx = dx - L*dx / fabs(dx);
				if (fabs(dy)>0.5*L)
					dy = dy - L*dy / fabs(dy);
				if (fabs(dz)>0.5*L)
					dz = dz - L*dz / fabs(dz);
				r = sqrt(pow(dx, 2) + pow(dy, 2) + pow(dz, 2));
                                wij = 0.0;
				wij = M[j] * force_softening_cuda(r, beta_priv);
				Fx_tmp += wij*(dx);
				Fy_tmp += wij*(dy);
				Fz_tmp += wij*(dz);

			}
			F[3*(i-ID_min)] += Fx_tmp;
			F[3*(i-ID_min)+1] += Fy_tmp;
			F[3*(i-ID_min)+2] += Fz_tmp;
			Fx_tmp = Fy_tmp = Fz_tmp = 0.0;
		}
	}
	else if (IS_PERIODIC >= 2)
	{
		// Full periodic case: multiple images are used (Ewald lookup table)
		for (i = (ID_min+id); i<=ID_max; i+=blockDim.x*gridDim.x)
		{
			for (j = 0; j<N; j++)
			{
				beta_priv = (SOFT_LENGTH[i]+SOFT_LENGTH[j]);
				//calculating particle distances
				dx = (xx[j] - xx[i]);
				dy = (xy[j] - xy[i]);
				dz = (xz[j] - xz[i]);
				//Getting the softened nearest image force
				if (fabs(dx)>0.5*L)
					dx = dx - L*dx / fabs(dx);
				if (fabs(dy)>0.5*L)
					dy = dy - L*dy / fabs(dy);
				if (fabs(dz)>0.5*L)
					dz = dz - L*dz / fabs(dz);
				r = sqrt(pow(dx, 2) + pow(dy, 2) + pow(dz, 2));
                                wij = 0.0;
				wij = force_softening_cuda(r, beta_priv);
				//Calculating the Ewald force correction based on the lookup table
				ewald_interpolate_cuda(NewaldGrid, L, EwaldTable, dx, dy, dz, D);
				Fx_tmp += M[j] * (wij*dx - D[0]);
				Fy_tmp += M[j] * (wij*dy - D[1]);
				Fz_tmp += M[j] * (wij*dz - D[2]);

			}
			F[3*(i-ID_min)] += Fx_tmp;
			F[3*(i-ID_min)+1] += Fy_tmp;
			F[3*(i-ID_min)+2] += Fz_tmp;
			Fx_tmp = Fy_tmp = Fz_tmp = 0.0;
		}
	}

}
#endif

#if defined(PERIODIC_Z)  && !defined(USE_BH)
// Direct summation for S^1xR^2 topology.
#ifdef PERIODIC_Z_NOLOOKUP
// Direct summation over multiple real-space images in periodic Z direction
__global__ void ForceKernel_periodic_z(int N, const REAL *xx, const REAL *xy, const REAL *xz, REAL *F, const int IS_PERIODIC, const REAL* M, const REAL* SOFT_LENGTH, const REAL L, const REAL Rsim, const REAL mass_in_unit_sphere, const REAL* RADIAL_FORCE_TABLE, const REAL RADIAL_FORCE_TABLE_SIZE, const REAL DE, const int COSMOLOGY, const int COMOVING_INTEGRATION, int ID_min, int ID_max)
{
    REAL Fx_tmp, Fy_tmp, Fz_tmp;
    REAL r, dx, dy, dz, dz_ewald, wij, beta_priv, ewald_cut, r_xy, cylindrical_force_correction;
    int i, j, m, id, ewald_max;
    id = blockIdx.x * blockDim.x + threadIdx.x;
    Fx_tmp = Fy_tmp = Fz_tmp = 0.0;
	ewald_max = IS_PERIODIC+1;
	ewald_cut = (((REAL) ewald_max)-0.4)*L;
    if (IS_PERIODIC == 1)
    {
        for (i = (ID_min+id); i<=ID_max; i+=blockDim.x*gridDim.x)
        {
            for (j = 0; j<N; j++)
            {
                beta_priv = (SOFT_LENGTH[i]+SOFT_LENGTH[j]);
                // Calculating particle distances
                dx = (xx[j] - xx[i]);
                dy = (xy[j] - xy[i]);
                dz = (xz[j] - xz[i]);
                
                // In this case, we use only the nearest image in Z direction (using fabs would be slower)
                if (dz >  0.5 * L)
					dz -= L;
				else if (dz < -0.5 * L)
					dz += L;
                    
                r = sqrt(dx*dx + dy*dy + dz*dz); //using x*x instead of pow for better performance
                wij = M[j] * force_softening_cuda(r, beta_priv);
                
                Fx_tmp += wij*(dx);
                Fy_tmp += wij*(dy);
                Fz_tmp += wij*(dz);
            }
            
            // Adding the external force from the outside of the simulation volume
            // Only include this in the X and Y directions
            if(COSMOLOGY == 1 && COMOVING_INTEGRATION == 1)
            {
				r_xy = sqrt(xx[i]*xx[i] + xy[i]*xy[i]); //using x*x instead of pow for better performance
				cylindrical_force_correction = get_cylindrical_force_correction(r_xy, Rsim, RADIAL_FORCE_TABLE, RADIAL_FORCE_TABLE_SIZE);
                Fx_tmp += mass_in_unit_sphere * xx[i] * cylindrical_force_correction;
                Fy_tmp += mass_in_unit_sphere * xy[i] * cylindrical_force_correction;
            }
            else if(COSMOLOGY == 1 && COMOVING_INTEGRATION == 0)
            {
                Fx_tmp += DE * xx[i];
                Fy_tmp += DE * xy[i];
            }
            
            F[3*(i-ID_min)] += Fx_tmp;
            F[3*(i-ID_min)+1] += Fy_tmp;
            F[3*(i-ID_min)+2] += Fz_tmp;
            Fx_tmp = Fy_tmp = Fz_tmp = 0.0;
        }
    }
    else
    {
		//  if IS_PERIODIC >= 2 we use multiple real-space images directly
        for (i = (ID_min+id); i<=ID_max; i+=blockDim.x*gridDim.x)
        {
            for (j = 0; j<N; j++)
            {
                beta_priv = (SOFT_LENGTH[i]+SOFT_LENGTH[j]);
                
                // Calculating particle distances inside the simulation box
                dx = (xx[j] - xx[i]);
                dy = (xy[j] - xy[i]);
                dz = (xz[j] - xz[i]);
                
                // In here we use multiple images, but only in the z direction
                for (m = -ewald_max; m < ewald_max+1; m++)
                {
					//calculating the distance in the z direction
					dz_ewald = dz+((REAL) m)*L;
                    r = sqrt(dx*dx + dy*dy + dz_ewald*dz_ewald); //using x*x instead of pow for better performance
                    wij = 0.0;
                    
                    if (fabs(dz_ewald) < ewald_cut)
                    {
						wij = M[j] * force_softening_cuda(r, beta_priv);
                        Fx_tmp += wij*(dx);
                        Fy_tmp += wij*(dy);
                        Fz_tmp += wij*(dz_ewald);
                    }
                }
                
                F[3*(i-ID_min)] += Fx_tmp;
                F[3*(i-ID_min)+1] += Fy_tmp;
                F[3*(i-ID_min)+2] += Fz_tmp;
                Fx_tmp = Fy_tmp = Fz_tmp = 0.0;
            }
            
            // Adding the external force from the outside of the simulation volume
            // Only include this in the X and Y directions
            if(COSMOLOGY == 1 && COMOVING_INTEGRATION == 1)
            {
				r_xy = sqrt(xx[i]*xx[i] + xy[i]*xy[i]); //using x*x instead of pow for better performance
				cylindrical_force_correction = get_cylindrical_force_correction(r_xy, Rsim, RADIAL_FORCE_TABLE, RADIAL_FORCE_TABLE_SIZE);
                F[3*(i-ID_min)] += mass_in_unit_sphere * xx[i] * cylindrical_force_correction;
                F[3*(i-ID_min)+1] += mass_in_unit_sphere * xy[i] * cylindrical_force_correction;
            }
            else if(COSMOLOGY == 1 && COMOVING_INTEGRATION == 0)
            {
                F[3*(i-ID_min)] += DE * xx[i];
                F[3*(i-ID_min)+1] += DE * xy[i];
            } //non-comoving integration is not implemented for periodic_z (yet?)
        }
    }
}
#else
//Using Ewald lookup table for periodic_z force calculation
__global__ void ForceKernel_periodic_z(const int N, const REAL *xx, const REAL *xy, const REAL *xz, REAL *F, const int IS_PERIODIC, const REAL* M, const REAL* SOFT_LENGTH, const REAL L, const REAL Rsim, const REAL mass_in_unit_sphere, const REAL* RADIAL_FORCE_TABLE, const int RADIAL_FORCE_TABLE_SIZE, const REAL* EWALD_TABLE, const size_t EWALD_TABLE_SIZE_RHO, const size_t EWALD_TABLE_SIZE_Z, const REAL DE, const int COSMOLOGY, const int COMOVING_INTEGRATION, int ID_min, int ID_max)
{
    REAL Fx_tmp, Fy_tmp, Fz_tmp;
	REAL D[3];
    REAL r, dx, dy, dz, wij, beta_priv, r_xy, cylindrical_force_correction;
    int i, j, id;
    id = blockIdx.x * blockDim.x + threadIdx.x;
    Fx_tmp = Fy_tmp = Fz_tmp = 0.0;
    if (IS_PERIODIC == 1)
    {
		//Quasi-periodic case: only the nearest image is used
        for (i = (ID_min+id); i<=ID_max; i+=blockDim.x*gridDim.x)
        {
            for (j = 0; j<N; j++)
            {
                beta_priv = (SOFT_LENGTH[i]+SOFT_LENGTH[j]);
                // Calculating particle distances
                dx = (xx[j] - xx[i]);
                dy = (xy[j] - xy[i]);
                dz = (xz[j] - xz[i]);
                
                // In this case, we use only the nearest image in Z direction (using fabs would be slower)
                if (dz >  0.5 * L)
					dz -= L;
				else if (dz < -0.5 * L)
					dz += L;
                    
                r = sqrt(dx*dx + dy*dy + dz*dz); //using x*x instead of pow for better performance
                wij = M[j] * force_softening_cuda(r, beta_priv);
                Fx_tmp += wij*(dx);
                Fy_tmp += wij*(dy);
                Fz_tmp += wij*(dz);
            }
            
            // Adding the external force from the outside of the simulation volume
            // Only include this in the X and Y directions
            if(COSMOLOGY == 1 && COMOVING_INTEGRATION == 1)
            {
				r_xy = sqrt(xx[i]*xx[i] + xy[i]*xy[i]); //using x*x instead of pow for better performance
				cylindrical_force_correction = get_cylindrical_force_correction(r_xy, Rsim, RADIAL_FORCE_TABLE, RADIAL_FORCE_TABLE_SIZE);
                Fx_tmp += mass_in_unit_sphere * xx[i] * cylindrical_force_correction;
                Fy_tmp += mass_in_unit_sphere * xy[i] * cylindrical_force_correction;
            }
            else if(COSMOLOGY == 1 && COMOVING_INTEGRATION == 0)
            {
                Fx_tmp += DE * xx[i];
                Fy_tmp += DE * xy[i];
            }
            
            F[3*(i-ID_min)] += Fx_tmp;
            F[3*(i-ID_min)+1] += Fy_tmp;
            F[3*(i-ID_min)+2] += Fz_tmp;
            Fx_tmp = Fy_tmp = Fz_tmp = 0.0;
        }
    }
    else
    {
		//  Full periodic case: using Ewald lookup table
        for (i = (ID_min+id); i<=ID_max; i+=blockDim.x*gridDim.x)
        {
            for (j = 0; j<N; j++)
            {
                beta_priv = (SOFT_LENGTH[i]+SOFT_LENGTH[j]);
                // Calculating particle distances
                dx = (xx[j] - xx[i]);
                dy = (xy[j] - xy[i]);
                dz = (xz[j] - xz[i]);
                
                // In this case, we use only the nearest image in Z direction (using fabs would be slower)
                if (dz >  0.5 * L)
					dz -= L;
				else if (dz < -0.5 * L)
					dz += L;
                    
                r = sqrt(dx*dx + dy*dy + dz*dz); //using x*x instead of pow for better performance
                wij = force_softening_cuda(r, beta_priv);
				ewald_interpolate_D_cuda(EWALD_TABLE, EWALD_TABLE_SIZE_RHO, EWALD_TABLE_SIZE_Z, EWALD_LOOKUP_TABLE_RADIAL_EXTENT_FACTOR*Rsim, L, dx, dy, dz, D);
                Fx_tmp += M[j] * (wij*(dx) - D[0]);
                Fy_tmp += M[j] * (wij*(dy) - D[1]);
                Fz_tmp += M[j] * (wij*(dz) - D[2]);
            }
            // Adding the external force from the outside of the simulation volume
            // Only include this in the X and Y directions
            if(COSMOLOGY == 1 && COMOVING_INTEGRATION == 1)
            {
                Fx_tmp += mass_in_unit_sphere * xx[i];
                Fy_tmp += mass_in_unit_sphere * xy[i];
            }
            else if(COSMOLOGY == 1 && COMOVING_INTEGRATION == 0)
            {
                Fx_tmp += DE * xx[i];
                Fy_tmp += DE * xy[i];
            }
            
            F[3*(i-ID_min)] += Fx_tmp;
            F[3*(i-ID_min)+1] += Fy_tmp;
            F[3*(i-ID_min)+2] += Fz_tmp;
            Fx_tmp = Fy_tmp = Fz_tmp = 0.0;
        }
    }
}
#endif
#endif

#ifdef POINCARE_DODECAHEDRAL

/* 120 I* unit quaternions in GPU constant memory (copied from host PDS_I_STAR after pds_init()) */
__constant__ double PDS_I_STAR_DEV[120][4];

/* ── Device helpers ─────────────────────────────────────────────────────────── */
__device__ static inline double pds_dot4_dev(const double a[4], const double b[4])
{ return a[0]*b[0] + a[1]*b[1] + a[2]*b[2] + a[3]*b[3]; }

__device__ static inline void pds_quat_mult_dev(const double p[4], const double q[4], double out[4])
{
    out[0] = p[0]*q[0] - p[1]*q[1] - p[2]*q[2] - p[3]*q[3];
    out[1] = p[0]*q[1] + p[1]*q[0] + p[2]*q[3] - p[3]*q[2];
    out[2] = p[0]*q[2] - p[1]*q[3] + p[2]*q[0] + p[3]*q[1];
    out[3] = p[0]*q[3] + p[1]*q[2] - p[2]*q[1] + p[3]*q[0];
}

__device__ static inline double pds_chi_dev(const double p[4], const double q[4])
{
    double d = pds_dot4_dev(p, q);
    if(d >  1.0) d =  1.0;
    if(d < -1.0) d = -1.0;
    return acos(d);
}

__device__ static inline void pds_force_dir_dev(const double p[4], const double q[4], double t[4])
{
    double d = pds_dot4_dev(p, q);
    double len2 = 0.0;
    for(int k = 0; k < 4; k++) { t[k] = q[k] - d*p[k]; len2 += t[k]*t[k]; }
    if(len2 < 1.0e-24) { for(int k=0;k<4;k++) t[k]=0.0; return; }
    double inv = rsqrt(len2);
    for(int k = 0; k < 4; k++) t[k] *= inv;
}

/* Softened compensated kernel -- device mirror of pds_green_softened() in pds_group.h.
 * Keep the two in sync: Test 6 and the CPU/GPU cross-check compare them directly. */
__device__ static inline double pds_spline_factor_dev(double A, double beta)
{
    if(A >= beta) return 1.0/(A*A*A);
    double b2 = beta*beta, b3 = b2*beta, b4 = b3*beta, b5 = b4*beta, b6 = b5*beta;
    double A2 = A*A, A3 = A2*A;
    if(A > 0.5*beta)
        return -32.0/(3.0*b6)*A3 + 38.4/b5*A2 - 48.0/b4*A + 64.0/(3.0*b3) - (1.0/15.0)/A3;
    return 32.0/b6*A3 - 38.4/b5*A2 + 32.0/(3.0*b3);
}

/*  Variants that take the cosine of the separation, which the tree walk has
 *  already computed as the 4-dot of the two unit quaternions.  Using
 *      sin(chi)  = sqrt((1-d)(1+d)),   sin(2 chi) = 2 d sin(chi)
 *  removes the two double-precision sin() calls from every accepted
 *  interaction -- and the factored form sqrt((1-d)(1+d)) is as well
 *  conditioned as sin(acos(d)) near d = +-1 (both are limited by the
 *  conditioning of d itself, not by cancellation).                            */
__device__ static inline void pds_force_dir_d_dev(const double p[4], const double q[4],
                                                  double d, double t[4])
{
    double len2 = 0.0;
    for(int k = 0; k < 4; k++) { t[k] = q[k] - d*p[k]; len2 += t[k]*t[k]; }
    if(len2 < 1.0e-24) { for(int k=0;k<4;k++) t[k]=0.0; return; }
    double inv = rsqrt(len2);
    for(int k = 0; k < 4; k++) t[k] *= inv;
}

__device__ static inline double pds_green_soft_cd_dev(double chi, double d,
                                                      double R, double beta)
{
    if(chi < 1.0e-12 || chi > 3.14159265358979 - 1.0e-12) return 0.0;
    double s = sin(chi);
    double A = R * s;
    /*  sin(2 chi) = 2 cos(chi) sin(chi), and cos(chi) is the 4-dot the traversal
     *  already computed -- so this second sine is free.  The first one is kept:
     *  A = R sin(chi) is what the softened kernel actually evaluates, and the
     *  alternative sqrt((1-d)(1+d)) is no better conditioned than sin(acos(d)) as
     *  d -> 1, so for the closest pairs the two forms disagree at the level of the
     *  code's own uncertainty (up to ~4e-5 relative, measured on a z=0 field).
     *  Keeping sin(chi) makes A bit-identical to the previous kernel; the residual
     *  difference in `frac` is harmless because frac << 1 and only (1-frac) is
     *  used.                                                                       */
    double frac = (2.0*chi - 2.0*d*s) / (2.0*3.14159265358979);
    if(chi >= 0.5*3.14159265358979 || A >= beta) return (1.0 - frac) / (A * A);
    return (1.0 - frac) * A * pds_spline_factor_dev(A, beta);
}

__device__ static inline double pds_green_soft_dev(double chi, double R, double beta)
{
    if(chi < 1.0e-12 || chi > 3.14159265358979 - 1.0e-12) return 0.0;
    double s = sin(chi);
    double A = R * s;
    double frac = (2.0*chi - sin(2.0*chi)) / (2.0*3.14159265358979);
    if(chi >= 0.5*3.14159265358979 || A >= beta) return (1.0 - frac) / (A * A);
    return (1.0 - frac) * A * pds_spline_factor_dev(A, beta);
}

__device__ static inline double pds_green_comp_dev(double chi, double R)
{
    /* Background-compensated S^3 kernel: [1 - V(chi)/V_S3] / (R^2 sin^2 chi).
     * REQUIRED for image summation: the bare kernel cancels identically over
     * the antipodal +-g image pairs of I* (see pds_group.h). */
    if(chi < 1.0e-12 || chi > 3.14159265358979 - 1.0e-12) return 0.0;
    double s = sin(chi);
    double frac = (2.0*chi - sin(2.0*chi)) / (2.0*3.14159265358979);
    return (1.0 - frac) / (R * R * s * s);
}

/*  PDS force kernel.
 *
 *  Each thread handles one field particle i.
 *  IS_PERIODIC >= 2: EXACT summation over all 120 I* images of every source j
 *  (including the 119 non-trivial self-images for j == i) with the
 *  background-compensated kernel.  S^3 is compact, so the image sum is exact
 *  and no Ewald table is needed.
 *  IS_PERIODIC == 1: nearest-image-only mode (same compensated kernel).
 *
 *  Force is stored as the last 3 components of the 4D tangent vector.        */
__global__ void ForceKernel_pds(
    int n, const int N,
    const REAL* pds_q,          /* 4*N quaternion positions */
    REAL* F,                    /* 3*N force output (zeroed by caller)          */
    const int IS_PERIODIC,
    const REAL* Mdev,
    const REAL* soft_dev,
    const double R_curv,
    int ID_min, int ID_max)
{
    const int tid    = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;

    for(int ii = tid; ii < n; ii += stride)
    {
        int i = ID_min + ii;
        if(i > ID_max) break;

        double qi[4];
        for(int k=0;k<4;k++) qi[k] = (double)pds_q[4*i+k];

        double F0 = 0.0, Fx = 0.0, Fy = 0.0, Fz = 0.0;

        for(int j = 0; j < N; j++)
        {
            double qj[4];
            for(int k=0;k<4;k++) qj[k] = (double)pds_q[4*j+k];

            double soft = (double)(soft_dev[i] + soft_dev[j]);

            if(IS_PERIODIC >= 2)
            {
                /* Exact summation over all 120 I* images (incl. self-images for j == i) */
                for(int g = 0; g < 120; g++) {
                    double gq[4];
                    double g_elem[4] = { PDS_I_STAR_DEV[g][0], PDS_I_STAR_DEV[g][1],
                                         PDS_I_STAR_DEV[g][2], PDS_I_STAR_DEV[g][3] };
                    pds_quat_mult_dev(g_elem, qj, gq);
                    double chi_g = pds_chi_dev(qi, gq);
                    /* skip the trivial identity self-image / exact antipode
                     * BEFORE applying the softening floor */
                    if(chi_g < 1.0e-12 || chi_g > 3.14159265358979 - 1.0e-12) continue;
                    double t4[4];
                    pds_force_dir_dev(qi, gq, t4);
                    double fmag = (double)Mdev[j] * pds_green_soft_dev(chi_g, R_curv, soft);
                    F0 += fmag * t4[0];
                    Fx += fmag * t4[1];
                    Fy += fmag * t4[2];
                    Fz += fmag * t4[3];
                }
            }
            else
            {
                /* Nearest-image-only mode */
                if(j == i) continue;
                double chi_nearest = 1.0e30;
                double qn[4] = {1.0, 0.0, 0.0, 0.0};
                for(int g = 0; g < 120; g++) {
                    double gq[4];
                    double g_elem[4] = { PDS_I_STAR_DEV[g][0], PDS_I_STAR_DEV[g][1],
                                         PDS_I_STAR_DEV[g][2], PDS_I_STAR_DEV[g][3] };
                    pds_quat_mult_dev(g_elem, qj, gq);
                    double chi_g = pds_chi_dev(qi, gq);
                    if(chi_g < chi_nearest) { chi_nearest = chi_g; for(int k=0;k<4;k++) qn[k]=gq[k]; }
                }
                if(chi_nearest >= 3.14159265358979 - 1.0e-10) continue;

                double t4[4];
                pds_force_dir_dev(qi, qn, t4);
                double fmag = (double)Mdev[j] * pds_green_soft_dev(chi_nearest, R_curv, soft);

                F0 += fmag * t4[0];
                Fx += fmag * t4[1];
                Fy += fmag * t4[2];
                Fz += fmag * t4[3];
            }
        }

        /* Stereographic pushforward of the 4D geodesic tangent (see forces.cc):
         *     dx_i = ( R*t_{i+1} - x_i*t_0 ) / Omega,  Omega = 2R^2/(R^2+r^2) = 1+q0,
         * with the overall R absorbed into the kernel normalization and
         * x_i/R = q_{i+1}/(1+q0). */
#ifdef PDS_INTRINSIC
        atomicAdd(&F[3*ii],   (REAL)Fx);      /* raw tangent: see forces.cc */
        atomicAdd(&F[3*ii+1], (REAL)Fy);
        atomicAdd(&F[3*ii+2], (REAL)Fz);
#else
        double invOmega = 1.0/(1.0 + qi[0]);
        double c0 = F0 * invOmega;
        atomicAdd(&F[3*ii],   (REAL)((Fx - qi[1]*c0)*invOmega));
        atomicAdd(&F[3*ii+1], (REAL)((Fy - qi[2]*c0)*invOmega));
        atomicAdd(&F[3*ii+2], (REAL)((Fz - qi[3]*c0)*invOmega));
#endif
    }
}

#if defined(USE_BH)
/* ════════════════════════════════════════════════════════════════════════════
 *  PDS Barnes-Hut tree force on the GPU.
 *
 *  The octree is built and flattened on the host (cheap, O(N log N)); the GPU
 *  does the expensive traversal.  The flattened tree is stored in DFS preorder
 *  with an "escape" (skip) pointer per node, so each GPU thread walks it
 *  iteratively (no recursion, no per-thread stack):
 *      idx = 0
 *      while idx < nnodes:
 *          if leaf or opening-test passes:  accumulate; idx = node.escape
 *          else:                            idx = idx + 1   (descend: preorder)
 *  As on the CPU (forces_pds_bh in forces.cc) the opening test is evaluated
 *  PER I* image in the geodesic metric, so each thread does 120 walks; the
 *  ~107 genuinely-far images terminate near the root.
 * ════════════════════════════════════════════════════════════════════════════ */

/* Flattened octree node for the GPU (POD, SoA-free for simplicity). */
/*  Device-side node.  The host precomputes the node's *unit quaternion* qc
 *  (inverse stereographic image of its COM) and its opening angle `ang`, both
 *  of which are independent of the particle and of the group element -- the
 *  original kernel recomputed them from com[] inside the 120-image loop, i.e.
 *  once per (particle, image, node visit).                                    */
struct PDSNodeDev {
    double qc[4];    /* inverse-stereographic COM on S^3 (unit)               */
    double ang;      /* 2*R*nodesize/(R^2+r^2): the Barnes-Hut opening angle  */
    double mass;
    double soft;
    int    escape;
    int    is_leaf;  /* 0: internal, positive: particle index + 1, -1: grouped leaf */
};

struct PDSNodeGPU {
    REAL com[3];     /* centre of mass in stereographic coords */
    REAL mass;
    REAL soft;       /* mass-weighted softening length          */
    REAL nodesize;   /* cube side                               */
    int  escape;     /* index of next node after this subtree   */
    int  is_leaf;    /* 0: internal, positive: particle index + 1, -1: grouped leaf */
};

/* ── Morton-code (Z-order) tree build ───────────────────────────────────────
 *  Builds the SAME flattened octree as a recursive insert (same cubic dyadic
 *  cells of the root box, same per-node COM/mass/softening, same DFS order and
 *  escape pointers — up to floating-point associativity in the COM sums), but
 *  far faster: O(N log N) with a tiny constant and no per-node allocation.
 *  Particles sorted by Morton code are already in octree DFS order, so each
 *  internal node is a contiguous range that splits into <=8 contiguous child
 *  ranges by the next 3 Morton bits.  The dominant cost (the sort) parallelises.
 *
 *  The Morton bit order matches the recursive build's octant() convention
 *  (bit0=x, bit1=y, bit2=z), so the trees are structurally identical.          */
#define PDS_MORTON_LEVELS 21          /* 21 bits/axis -> 63-bit key in a uint64 */

static inline uint64_t pds_expand_bits21(uint64_t v)
{
    v &= 0x1fffffULL;
    v = (v | v << 32) & 0x1f00000000ffffULL;
    v = (v | v << 16) & 0x1f0000ff0000ffULL;
    v = (v | v << 8)  & 0x100f00f00f00f00fULL;
    v = (v | v << 4)  & 0x10c30c30c30c30c3ULL;
    v = (v | v << 2)  & 0x1249249249249249ULL;
    return v;
}
static inline uint64_t pds_morton3(uint32_t xi, uint32_t yi, uint32_t zi)
{
    return pds_expand_bits21(xi) | (pds_expand_bits21(yi)<<1) | (pds_expand_bits21(zi)<<2);
}

struct PDSMortonKey { uint64_t key; int idx; };
struct PDSAgg { double m, mx, my, mz, ms; };   /* mass and mass-weighted sums   */

/*  Recursive range split.  keys[lo,hi) is sorted by Morton code; emits this
 *  node and its subtree into out[] in DFS preorder and returns the range's
 *  mass-weighted aggregate so the parent can accumulate its own COM.           */
static PDSAgg pds_morton_build(const PDSMortonKey* keys, int lo, int hi, int level,
                               const REAL* X, const REAL* Mass, const REAL* Soft,
                               double nodesize, std::vector<PDSNodeGPU>& out)
{
    int me = (int)out.size();
    out.push_back(PDSNodeGPU());                  /* reserve slot */
    PDSAgg a = {0,0,0,0,0};
    bool leaf = (hi - lo <= 1) || (level >= PDS_MORTON_LEVELS);

    if(leaf) {
        for(int p=lo; p<hi; p++) {
            int i = keys[p].idx;  double m = (double)Mass[i];
            a.m+=m; a.mx+=m*(double)X[3*i]; a.my+=m*(double)X[3*i+1];
            a.mz+=m*(double)X[3*i+2]; a.ms+=m*(double)Soft[i];
        }
    } else {
        int shift = 3*(PDS_MORTON_LEVELS-1-level);
        int p = lo;
        while(p < hi) {                            /* split into <=8 child ranges */
            int child = (int)((keys[p].key >> shift) & 7);
            int q = p+1;
            while(q < hi && (int)((keys[q].key >> shift) & 7) == child) q++;
            PDSAgg ca = pds_morton_build(keys, p, q, level+1, X, Mass, Soft, nodesize*0.5, out);
            a.m+=ca.m; a.mx+=ca.mx; a.my+=ca.my; a.mz+=ca.mz; a.ms+=ca.ms;
            p = q;
        }
    }

    double inv = (a.m > 0.0) ? 1.0/a.m : 0.0;
    PDSNodeGPU g;
    g.com[0]=(REAL)(a.mx*inv); g.com[1]=(REAL)(a.my*inv); g.com[2]=(REAL)(a.mz*inv);
    g.mass=(REAL)a.m; g.soft=(REAL)(a.ms*inv); g.nodesize=(REAL)nodesize;
    g.is_leaf = leaf ? (hi-lo == 1 ? keys[lo].idx+1 : -1) : 0;
    g.escape  = (int)out.size();
    out[me] = g;
    return a;
}

/* ── Parallel flatten ───────────────────────────────────────────────────────
 *  The DFS above is inherently sequential: a node's index and its escape
 *  pointer both depend on how many nodes precede it in the output.  Splitting
 *  it into a small serial "top" skeleton plus independent subtrees rooted at a
 *  fixed level makes the bulk of the work parallel while keeping the flattened
 *  tree *bit-identical* to the serial build -- each subtree is flattened by the
 *  same recursion, and every top node still accumulates its child aggregates
 *  left-to-right, so the COM/softening sums associate in exactly the same
 *  order.  (Validate with PDS_TREE_SERIAL=1, which restores the serial path.)  */
#define PDS_TREE_SPLIT_LEVEL 4        /* <= 8^4 = 4096 independent subtrees    */

struct PDSSubtree { int lo, hi, level; double nodesize; size_t base, nnode; PDSAgg agg; };
struct PDSTopNode { size_t idx; PDSNodeGPU node; };

/*  Phase A (serial, <=4096 steps): record the subtree roots in DFS preorder.  */
static void pds_morton_collect(const PDSMortonKey* keys, int lo, int hi, int level,
                               double nodesize, std::vector<PDSSubtree>& subs)
{
    bool leaf = (hi - lo <= 1) || (level >= PDS_MORTON_LEVELS);
    if(leaf || level >= PDS_TREE_SPLIT_LEVEL) {
        PDSSubtree t;
        t.lo=lo; t.hi=hi; t.level=level; t.nodesize=nodesize;
        t.base=0; t.nnode=0; t.agg.m=t.agg.mx=t.agg.my=t.agg.mz=t.agg.ms=0.0;
        subs.push_back(t);
        return;
    }
    int shift = 3*(PDS_MORTON_LEVELS-1-level);
    int p = lo;
    while(p < hi) {
        int child = (int)((keys[p].key >> shift) & 7);
        int q = p+1;
        while(q < hi && (int)((keys[q].key >> shift) & 7) == child) q++;
        pds_morton_collect(keys, p, q, level+1, nodesize*0.5, subs);
        p = q;
    }
}

/*  Phase C (serial, top skeleton only): assign output slots now that every
 *  subtree's node count is known, and stage the top nodes for writing.        */
static PDSAgg pds_morton_layout(const PDSMortonKey* keys, int lo, int hi, int level,
                                double nodesize, std::vector<PDSSubtree>& subs,
                                size_t& sub_i, size_t& pos,
                                std::vector<PDSTopNode>& tops)
{
    bool leaf = (hi - lo <= 1) || (level >= PDS_MORTON_LEVELS);
    if(leaf || level >= PDS_TREE_SPLIT_LEVEL) {
        subs[sub_i].base = pos;
        pos += subs[sub_i].nnode;
        return subs[sub_i++].agg;
    }
    size_t me = pos++;
    PDSAgg a = {0,0,0,0,0};
    int shift = 3*(PDS_MORTON_LEVELS-1-level);
    int p = lo;
    while(p < hi) {
        int child = (int)((keys[p].key >> shift) & 7);
        int q = p+1;
        while(q < hi && (int)((keys[q].key >> shift) & 7) == child) q++;
        PDSAgg ca = pds_morton_layout(keys, p, q, level+1, nodesize*0.5,
                                      subs, sub_i, pos, tops);
        a.m+=ca.m; a.mx+=ca.mx; a.my+=ca.my; a.mz+=ca.mz; a.ms+=ca.ms;
        p = q;
    }
    double inv = (a.m > 0.0) ? 1.0/a.m : 0.0;
    PDSTopNode tn; tn.idx = me;
    tn.node.com[0]=(REAL)(a.mx*inv); tn.node.com[1]=(REAL)(a.my*inv);
    tn.node.com[2]=(REAL)(a.mz*inv);
    tn.node.mass=(REAL)a.m; tn.node.soft=(REAL)(a.ms*inv);
    tn.node.nodesize=(REAL)nodesize;
    tn.node.is_leaf = 0;
    tn.node.escape  = (int)pos;
    tops.push_back(tn);
    return a;
}

static void pds_morton_build_par(const PDSMortonKey* keys, int N,
                                 const REAL* X, const REAL* Mass, const REAL* Soft,
                                 double nodesize, std::vector<PDSNodeGPU>& out)
{
    static std::vector<PDSSubtree>               subs;
    static std::vector<std::vector<PDSNodeGPU> > bufs;   /* reused: keeps capacity */
    static std::vector<PDSTopNode>               tops;

    subs.clear(); tops.clear();
    pds_morton_collect(keys, 0, N, 0, nodesize, subs);
    const long ns = (long)subs.size();
    if((long)bufs.size() < ns) bufs.resize(ns);

    /* Phase B: flatten each subtree independently. */
    #pragma omp parallel for schedule(dynamic,1)
    for(long t=0; t<ns; t++) {
        bufs[t].clear();
        subs[t].agg   = pds_morton_build(keys, subs[t].lo, subs[t].hi, subs[t].level,
                                         X, Mass, Soft, subs[t].nodesize, bufs[t]);
        subs[t].nnode = bufs[t].size();
    }

    size_t pos = 0, sub_i = 0;
    pds_morton_layout(keys, 0, N, 0, nodesize, subs, sub_i, pos, tops);

    out.resize(pos);          /* note: no clear() -- avoids re-zeroing each step */

    /* Phase D: splice the subtrees in, rebasing their escape pointers. */
    #pragma omp parallel for schedule(dynamic,1)
    for(long t=0; t<ns; t++) {
        const size_t b = subs[t].base;
        const std::vector<PDSNodeGPU>& v = bufs[t];
        for(size_t j=0; j<v.size(); j++) {
            PDSNodeGPU g = v[j];
            g.escape += (int)b;
            out[b+j] = g;
        }
    }
    for(size_t t=0; t<tops.size(); t++) out[tops[t].idx] = tops[t].node;
}

/*  PDSNodeGPU -> PDSNodeDev, on the device.
 *  The node quaternion and opening angle depend only on the node, so hoisting them
 *  out of the (particle, image, visit) loop is a pure win -- but the arithmetic has
 *  to stay on the GPU.  Computing it on the host instead lets gcc and nvcc contract
 *  the `cx*cx + cy*cy + cz*cz` sum into FMAs differently, which perturbs r2 in the
 *  last bit and flips the Barnes-Hut acceptance test for nodes sitting exactly on
 *  the opening-angle threshold.  Done here, the expressions are compiled by the same
 *  compiler for the same target as the original in-kernel code, so the acceptance
 *  test stays bit-identical.                                                       */
__global__ void PDSTreeConvertKernel(int nnodes, const PDSNodeGPU* __restrict__ in,
                                     PDSNodeDev* __restrict__ out, const double R_curv)
{
    const double R2 = R_curv*R_curv;
    for(int j = blockIdx.x*blockDim.x + threadIdx.x; j < nnodes; j += blockDim.x*gridDim.x)
    {
        const PDSNodeGPU nd = in[j];
        double cx=(double)nd.com[0], cy=(double)nd.com[1], cz=(double)nd.com[2];
        double r2 = cx*cx + cy*cy + cz*cz;
        double dn = R2 + r2;
        PDSNodeDev o;
        o.qc[0] = (R2-r2)/dn;
        o.qc[1] = 2.0*R_curv*cx/dn;
        o.qc[2] = 2.0*R_curv*cy/dn;
        o.qc[3] = 2.0*R_curv*cz/dn;
        o.ang     = 2.0*R_curv*(double)nd.nodesize / dn;
        o.mass    = (double)nd.mass;
        o.soft    = (double)nd.soft;
        o.escape  = nd.escape;
        o.is_leaf = nd.is_leaf;
        out[j] = o;
    }
}

/*  Barnes-Hut traversal over the 120 images of the binary icosahedral group.
 *
 *  The image rotation `qg = g (x) qc` is kept *inside* the walk, where the original
 *  kernel had it.  It can be lifted out -- left multiplication by a unit quaternion
 *  is an isometry, so chi(qi, g (x) qc) = chi(gbar (x) qi, qc), and the tangents can
 *  then be summed in the image frame and rotated back once per image instead of
 *  transforming every node.  That was implemented and measured: ~4% faster, exact
 *  algebraically -- and not kept, because the reassociation perturbs the dot product
 *  for *every* interaction, which moves every particle by ~2.5e-13.  Leaving the
 *  rotation here keeps ~84% of particles bit-identical to the pre-2026-09 kernel.
 *  4% is not worth giving that up.                                                */
__global__ void ForceKernel_pds_bh(
    int n, const REAL* pds_q, REAL* F,
    const REAL* soft, const PDSNodeDev* tree, int nnodes,
    const double R_curv, const double theta2,
    int ID_min, int ID_max, const int* perm)
{
    const int tid    = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;

    /*  Round the grid-stride loop up to a whole number of strides so that every
     *  thread of a warp executes the same iteration count and can take part in
     *  the __any_sync() below; out-of-range threads are inert.                 */
    const int nround = ((n + stride - 1)/stride)*stride;

    for(int ii = tid; ii < nround; ii += stride)
    {
        const bool valid = (ii < n) && (ID_min + ii <= ID_max);
        int i = valid ? (perm ? perm[ID_min + ii] : ID_min + ii) : ID_min;
        const int o = ii;                 /* contiguous per-GPU output slot */

        double qi[4]; for(int k=0;k<4;k++) qi[k]=(double)pds_q[4*i+k];
        double soft_i = (double)soft[i];
        double F0=0.0, Fx=0.0, Fy=0.0, Fz=0.0;

        for(int g=0; g<120; g++)
        {

            /*  Warp-cooperative walk.  The warp advances through the *union* of
             *  its threads' traversals, so tree[idx] is a single broadcast load
             *  rather than 32 scattered ones and the loop never diverges.  A
             *  thread that has accepted a node parks at that node's escape
             *  pointer and idles until the warp reaches it, so each thread still
             *  sums exactly the same nodes, in the same increasing-index order:
             *  the result is bit-identical to the per-thread walk.  Threads of a
             *  warp handle Z-order-adjacent particles, so the paths largely
             *  coincide and little work is wasted.                             */
            int idx = 0;
            int skipto = valid ? 0 : nnodes;    /* inert threads never activate */
            while(idx < nnodes)
            {
                const PDSNodeDev nd = tree[idx];
                bool open_it = false;
                if(idx >= skipto) {
                    if(nd.is_leaf > 0 && nd.is_leaf-1 == i && fabs(PDS_I_STAR_DEV[g][0]) > 1.0 - 1e-12) {
                        skipto = nd.escape;
                    } else {
                    double qg[4]; pds_quat_mult_dev(PDS_I_STAR_DEV[g], nd.qc, qg);
                    double d = pds_dot4_dev(qi, qg);
                    if(d >  1.0) d =  1.0;
                    if(d < -1.0) d = -1.0;
                    double chi = acos(d);
                    double ang = nd.ang;

                    if(nd.is_leaf || ang*ang < theta2*chi*chi) {
                        if(chi > 1e-12 && chi < 3.14159265358979 - 1e-12) {
                            double t[4]; pds_force_dir_d_dev(qi, qg, d, t);
                            double beta_pair = soft_i + nd.soft;
                            double fm = nd.mass * pds_green_soft_cd_dev(chi, d, R_curv, beta_pair);
                            F0 += fm*t[0];
                            Fx += fm*t[1]; Fy += fm*t[2]; Fz += fm*t[3];
                        }
                        skipto = nd.escape;
                    } else {
                        open_it = true;
                    }
                    }
                }
                idx = __any_sync(0xffffffffu, open_it) ? (idx + 1) : nd.escape;
            }
        }
        /* Stereographic pushforward of the 4D geodesic tangent (see forces.cc):
         *     dx_i = ( R*t_{i+1} - x_i*t_0 ) / Omega,  Omega = 2R^2/(R^2+r^2) = 1+q0,
         * with the overall R absorbed into the kernel normalization and
         * x_i/R = q_{i+1}/(1+q0). */
        if(!valid) continue;
#ifdef RANDOMIZE_BH
        F[4*o] = (REAL)F0;
        F[4*o+1] = (REAL)Fx;
        F[4*o+2] = (REAL)Fy;
        F[4*o+3] = (REAL)Fz;
#elif defined(PDS_INTRINSIC)
        F[3*o]   = (REAL)Fx;                 /* raw tangent: see forces.cc */
        F[3*o+1] = (REAL)Fy;
        F[3*o+2] = (REAL)Fz;
#else
        double invOmega = 1.0/(1.0 + qi[0]);
        double c0 = F0 * invOmega;
        F[3*o]   = (REAL)((Fx - qi[1]*c0)*invOmega);
        F[3*o+1] = (REAL)((Fy - qi[2]*c0)*invOmega);
        F[3*o+2] = (REAL)((Fz - qi[3]*c0)*invOmega);
#endif
    }
}

/* Persistent state, reused across force evaluations to avoid per-step
 * cudaMalloc/cudaFree and host (re)allocation. */
#define PDS_MAXGPU 64
static REAL*       g_dq[PDS_MAXGPU]    = {0};   /* device field quaternions (4N) */
static REAL*       g_dsoft[PDS_MAXGPU] = {0};   /* device softening (N)          */
static REAL*       g_dF[PDS_MAXGPU]    = {0};   /* device forces (3N or 4N)      */
/*  The device tree is built by streaming the host-layout nodes through a small
 *  staging buffer and converting them on the GPU, rather than mirroring the whole
 *  raw array in device memory.  At 1024^3 the full mirror would be ~50 GB per GPU
 *  -- most of the headroom on a 143 GB H200 -- while the stage below is ~0.4 GB.
 *  Two buffers on two streams so the next chunk's H2D overlaps the current
 *  chunk's conversion; reuse of a buffer is ordered by its own stream.          */
#define PDS_TREE_CHUNK_NODES (4u << 20)          /* 4M nodes -> 224 MB per buffer */
static PDSNodeGPU*  g_dstage[PDS_MAXGPU][2] = {{0}};
static cudaStream_t g_cstream[PDS_MAXGPU][2] = {{0}};
static size_t g_capStage[PDS_MAXGPU] = {0};
static PDSNodeDev* g_dtree[PDS_MAXGPU] = {0};   /* device tree, kernel layout    */
static size_t g_capN[PDS_MAXGPU]   = {0};       /* N for which dq/dsoft/dF sized  */
static size_t g_capTree[PDS_MAXGPU]= {0};       /* node capacity of dtree         */
static PDSNodeGPU* g_htree = NULL;              /* pinned host tree staging       */
static size_t g_capHtree = 0;
#ifndef RANDOMIZE_BH
static void*  g_reg_q = NULL;                   /* pinned-registered host arrays  */
#endif
static void*  g_reg_soft = NULL;
static int*   g_dperm[PDS_MAXGPU] = {0};        /* device Morton permutation      */
static size_t g_capPerm[PDS_MAXGPU] = {0};
static int*   g_hperm = NULL;                   /* pinned host Morton permutation */
static size_t g_capHperm = 0;

cudaError_t forces_pds_bh_cuda(REAL* pds_q, REAL* F, int n_GPU, int ID_min, int ID_max)
{
    cudaError_t cudaStatus = cudaSuccess;
    std::vector<cudaError_t> gpu_errors((size_t)n_GPU, cudaSuccess);
    int N_total = ID_max - ID_min + 1;
    double omp_start_time = omp_get_wtime();

    pds_init();
    double theta2 = (double)THETA * (double)THETA;

#ifdef RANDOMIZE_BH
    double rotation[4];
    pds_random_rotation(rotation);
    printf("MPI task %i: PDS octree random S^3 right-rotation quaternion (%.6g, %.6g, %.6g, %.6g).\n",
           rank, rotation[0], rotation[1], rotation[2], rotation[3]);
    std::vector<REAL> randomized_q(4*(size_t)N), randomized_x(3*(size_t)N);
    std::vector<unsigned char> wrap_group((size_t)N);
    std::vector<REAL> raw_force(4*(size_t)N_total);
    #pragma omp parallel for num_threads(HOST_OMP_THREADS)
    for (int i = 0; i < N; ++i)
        wrap_group[i] = pds_randomize_particle(pds_q+4*(size_t)i, (double)PDS_R_CURV, rotation,
                                               &randomized_q[4*(size_t)i], &randomized_x[3*(size_t)i]);
    const REAL *tree_x = randomized_x.data();
    REAL *field_q = randomized_q.data();
#else
    const REAL *tree_x = x;
    REAL *field_q = pds_q;
#endif
    /* ── Build the flattened octree on the host via a Morton sort (parallel) ── */
    REAL Max_radius = 0.0;
    #pragma omp parallel for reduction(max:Max_radius)
    for(int i=0;i<N;i++) {
        REAL r = sqrt(tree_x[3*i]*tree_x[3*i] + tree_x[3*i+1]*tree_x[3*i+1] + tree_x[3*i+2]*tree_x[3*i+2]);
        if(r > Max_radius) Max_radius = r;
    }
    double S0 = 2.00002 * (double)Max_radius;          /* root cube side          */
    double boxlo = -0.5*S0;
    const uint32_t CELLS = (uint32_t)1u << PDS_MORTON_LEVELS;
    double scale = (S0 > 0.0) ? (double)CELLS / S0 : 0.0;

    static std::vector<PDSMortonKey> keys;
    static std::vector<PDSNodeGPU>  tree;
    keys.resize(N);
    /*  The multi-GPU loops below leave the OpenMP thread count pinned at n_GPU,
     *  which would otherwise make the key fill, the sort and the flatten run
     *  single-threaded from the second step onward.  Borrow all host cores for
     *  the tree build and hand the setting back.                              */
    const int omp_saved = omp_get_max_threads();
    omp_set_num_threads(HOST_OMP_THREADS);
    #pragma omp parallel for
    for(int i=0;i<N;i++) {
        double ux = ((double)tree_x[3*i]   - boxlo)*scale;
        double uy = ((double)tree_x[3*i+1] - boxlo)*scale;
        double uz = ((double)tree_x[3*i+2] - boxlo)*scale;
        uint32_t xi = (ux<=0)?0:((ux>=CELLS-1)?CELLS-1:(uint32_t)ux);
        uint32_t yi = (uy<=0)?0:((uy>=CELLS-1)?CELLS-1:(uint32_t)uy);
        uint32_t zi = (uz<=0)?0:((uz>=CELLS-1)?CELLS-1:(uint32_t)uz);
        keys[i].key = pds_morton3(xi,yi,zi);
        keys[i].idx = i;
    }
    __gnu_parallel::sort(keys.begin(), keys.end(),
              [](const PDSMortonKey& a, const PDSMortonKey& b){ return a.key < b.key; });
    double t_rec0 = omp_get_wtime();
    if(N > 0) {
        if(getenv("PDS_TREE_SERIAL")) {
            tree.clear();
            pds_morton_build(keys.data(), 0, N, 0, tree_x, M, SOFT_LENGTH, S0, tree);
        } else {
            pds_morton_build_par(keys.data(), N, tree_x, M, SOFT_LENGTH, S0, tree);
        }
    } else tree.clear();
    double t_rec = omp_get_wtime() - t_rec0;
    omp_set_num_threads(omp_saved);
    int nnodes = (int)tree.size();
    double t_build = omp_get_wtime() - omp_start_time;
    if(rank==0 && getenv("PDS_TREE_PROF"))
        printf("      [tree: keys+sort %.4fs, flatten %.4fs, %d nodes]\n",
               t_build-t_rec, t_rec, nnodes);

    /* Stage the tree in pinned host memory (faster, async-capable H2D), and
     * register the field/softening arrays as pinned (one-time). */
    if(g_capHtree < (size_t)nnodes) {
        if(g_htree) cudaFreeHost(g_htree);
        size_t cap = (size_t)(nnodes*1.3) + 1024;
        cudaStatus = cudaMallocHost((void**)&g_htree, cap*sizeof(PDSNodeGPU));
        if(cudaStatus != cudaSuccess) {
            g_htree = NULL;
            g_capHtree = 0;
            fprintf(stderr, "PDS Barnes-Hut host tree allocation failed: %s\n", cudaGetErrorString(cudaStatus));
            ForceError = true;
            return cudaStatus;
        }
        g_capHtree = cap;
    }
    /*  Morton permutation: thread ii handles the ii-th particle in Z-order, so
     *  that the threads of a warp walk nearly the same path through the tree.  */
    /*  The Z-order runs over all N particles and does not respect an MPI
     *  decomposition, so this reassignment is only valid when the rank owns the
     *  whole array.  Multi-GPU within a rank is fine: the GPUs split the sorted
     *  order into contiguous slices.                                           */
    const bool use_perm = (getenv("PDS_NO_MORTON_THREADS") == NULL)
                          && (ID_min == 0) && (ID_max == N-1);
    if(use_perm) {
        if(g_capHperm < (size_t)N) {
            if(g_hperm) cudaFreeHost(g_hperm);
            size_t cap = (size_t)(N*1.05) + 1024;
            cudaStatus = cudaMallocHost((void**)&g_hperm, cap*sizeof(int));
            if(cudaStatus != cudaSuccess) {
                g_hperm = NULL;
                g_capHperm = 0;
                fprintf(stderr, "PDS Barnes-Hut host permutation allocation failed: %s\n", cudaGetErrorString(cudaStatus));
                ForceError = true;
                return cudaStatus;
            }
            g_capHperm = cap;
        }
        #pragma omp parallel for schedule(static) num_threads(HOST_OMP_THREADS)
        for(int j=0;j<N;j++) g_hperm[j] = keys[j].idx;
    }

    memcpy(g_htree, tree.data(), nnodes*sizeof(PDSNodeGPU));

#ifndef RANDOMIZE_BH
    if(g_reg_q != (void*)field_q) {
        if(g_reg_q) cudaHostUnregister(g_reg_q);
        if(cudaHostRegister(field_q, 4*(size_t)N*sizeof(REAL), cudaHostRegisterDefault) == cudaSuccess)
            g_reg_q = (void*)field_q;
        else { cudaGetLastError(); g_reg_q = NULL; }
    }
#endif
    if(g_reg_soft != (void*)SOFT_LENGTH) {
        if(g_reg_soft) cudaHostUnregister(g_reg_soft);
        if(cudaHostRegister(SOFT_LENGTH, (size_t)N*sizeof(REAL), cudaHostRegisterDefault) == cudaSuccess)
            g_reg_soft = (void*)SOFT_LENGTH;
        else { cudaGetLastError(); g_reg_soft = NULL; }
    }
    double t_gpu_start = omp_get_wtime();

    #pragma omp parallel num_threads(n_GPU)
    {
        int GPU_ID = omp_get_thread_num();
        auto run_gpu = [&]() {
        auto check_cuda = [&](cudaError_t status) {
            if(status != cudaSuccess) gpu_errors[GPU_ID] = status;
            return status == cudaSuccess;
        };
        if(!check_cuda(cudaSetDevice(GPU_ID))) return;
        /* __constant__ I* table is per device */
        if(!check_cuda(cudaMemcpyToSymbol(PDS_I_STAR_DEV, PDS_I_STAR, 120*4*sizeof(double)))) return;
        cudaDeviceProp deviceProp;
        if(!check_cuda(cudaGetDeviceProperties(&deviceProp, GPU_ID))) return;
        int mprocessors = deviceProp.multiProcessorCount;

        int N_GPU = N_total / n_GPU;
        int GPU_index_min = ID_min + GPU_ID * N_GPU;
        if(GPU_ID == n_GPU - 1) N_GPU = ID_max - GPU_index_min + 1;
        /* (Re)allocate persistent device buffers only when they need to grow. */
        if(g_capN[GPU_ID] < (size_t)N) {
            if(g_dq[GPU_ID])    cudaFree(g_dq[GPU_ID]);
            if(g_dsoft[GPU_ID]) cudaFree(g_dsoft[GPU_ID]);
            if(g_dF[GPU_ID])    cudaFree(g_dF[GPU_ID]);
            g_dq[GPU_ID] = NULL;
            g_dsoft[GPU_ID] = NULL;
            g_dF[GPU_ID] = NULL;
            g_capN[GPU_ID] = 0;
            if(!check_cuda(cudaMalloc((void**)&g_dq[GPU_ID], 4*(size_t)N*sizeof(REAL)))) return;
            if(!check_cuda(cudaMalloc((void**)&g_dsoft[GPU_ID], (size_t)N*sizeof(REAL)))) return;
#ifdef RANDOMIZE_BH
            if(!check_cuda(cudaMalloc((void**)&g_dF[GPU_ID], 4*(size_t)N*sizeof(REAL)))) return;
#else
            if(!check_cuda(cudaMalloc((void**)&g_dF[GPU_ID], 3*(size_t)N*sizeof(REAL)))) return;
#endif
            g_capN[GPU_ID] = (size_t)N;
        }
        if(g_capTree[GPU_ID] < (size_t)nnodes) {
            if(g_dtree[GPU_ID]) cudaFree(g_dtree[GPU_ID]);
            g_dtree[GPU_ID] = NULL;
            size_t cap = (size_t)(nnodes*1.3) + 1024;
            g_capTree[GPU_ID] = 0;
            if(!check_cuda(cudaMalloc((void**)&g_dtree[GPU_ID], cap*sizeof(PDSNodeDev)))) return;
            g_capTree[GPU_ID] = cap;
        }
        size_t chunk = (size_t)PDS_TREE_CHUNK_NODES;
        if((size_t)nnodes < chunk) chunk = (size_t)nnodes;
        if(g_capStage[GPU_ID] < chunk) {
            for(int b=0; b<2; b++) {
                if(g_dstage[GPU_ID][b]) cudaFree(g_dstage[GPU_ID][b]);
                g_dstage[GPU_ID][b] = NULL;
                g_capStage[GPU_ID] = 0;
                if(!check_cuda(cudaMalloc((void**)&g_dstage[GPU_ID][b], chunk*sizeof(PDSNodeGPU)))) return;
                if(!g_cstream[GPU_ID][b] && !check_cuda(cudaStreamCreate(&g_cstream[GPU_ID][b]))) return;
            }
            g_capStage[GPU_ID] = chunk;
        }

        double tp0 = omp_get_wtime();
        if(!check_cuda(cudaMemcpy(g_dq[GPU_ID], field_q, 4*(size_t)N*sizeof(REAL), cudaMemcpyHostToDevice))) return;
        if(!check_cuda(cudaMemcpy(g_dsoft[GPU_ID], SOFT_LENGTH, (size_t)N*sizeof(REAL), cudaMemcpyHostToDevice))) return;
        double tp1 = omp_get_wtime();
        for(size_t j0 = 0, b = 0; j0 < (size_t)nnodes; j0 += chunk, b ^= 1) {
            size_t m = (size_t)nnodes - j0; if(m > chunk) m = chunk;
            if(!check_cuda(cudaMemcpyAsync(g_dstage[GPU_ID][b], g_htree + j0, m*sizeof(PDSNodeGPU),
                                           cudaMemcpyHostToDevice, g_cstream[GPU_ID][b]))) return;
            PDSTreeConvertKernel<<<256, 256, 0, g_cstream[GPU_ID][b]>>>(
                (int)m, g_dstage[GPU_ID][b], g_dtree[GPU_ID] + j0, (double)PDS_R_CURV);
        }
        for(int b = 0; b < 2; ++b) {
            if(!check_cuda(cudaStreamSynchronize(g_cstream[GPU_ID][b]))) return;
        }
        if(use_perm) {
            if(g_capPerm[GPU_ID] < (size_t)N) {
                if(g_dperm[GPU_ID]) cudaFree(g_dperm[GPU_ID]);
                g_dperm[GPU_ID] = NULL;
                g_capPerm[GPU_ID] = 0;
                if(!check_cuda(cudaMalloc((void**)&g_dperm[GPU_ID], (size_t)N*sizeof(int)))) return;
                g_capPerm[GPU_ID] = (size_t)N;
            }
            if(!check_cuda(cudaMemcpy(g_dperm[GPU_ID], g_hperm, (size_t)N*sizeof(int), cudaMemcpyHostToDevice))) return;
        }
        double tp2 = omp_get_wtime();

        /* Loop bound is the per-GPU PARTICLE count N_GPU (not nthreads): the grid-stride
         * loop `for(ii=tid; ii<N_GPU; ii+=stride)` then covers ALL of this GPU's
         * particles.  Passing nthreads froze the last (N_GPU - nthreads) particles per
         * GPU whenever N_GPU > nthreads (~N > 4.3M on 4 GPUs). */
        ForceKernel_pds_bh<<<32*mprocessors, BLOCKSIZE>>>(
            N_GPU, g_dq[GPU_ID], g_dF[GPU_ID], g_dsoft[GPU_ID], g_dtree[GPU_ID], nnodes,
            (double)PDS_R_CURV, theta2,
            GPU_index_min, GPU_index_min + N_GPU - 1,
            use_perm ? g_dperm[GPU_ID] : NULL);
        if(!check_cuda(cudaDeviceSynchronize())) return;
        double tp3 = omp_get_wtime();

#ifdef RANDOMIZE_BH
        cudaError_t copy_status = cudaMemcpy(&raw_force[4*(size_t)(GPU_index_min - ID_min)], g_dF[GPU_ID], 4*(size_t)N_GPU*sizeof(REAL), cudaMemcpyDeviceToHost);
#else
        cudaError_t copy_status = cudaMemcpy(&F[3*(GPU_index_min - ID_min)], g_dF[GPU_ID], 3*N_GPU*sizeof(REAL), cudaMemcpyDeviceToHost);
#endif
        if(copy_status != cudaSuccess) gpu_errors[GPU_ID] = copy_status;
        if(GPU_ID==0 && rank==0 && getenv("PDS_GPU_PROF"))
            printf("      [gpu: H2D q+soft %.4fs, H2D tree %.4fs (%.0f MB), kernel %.4fs, D2H F %.4fs]\n",
                   tp1-tp0, tp2-tp1, nnodes*sizeof(PDSNodeGPU)/1048576.0, tp3-tp2,
                   omp_get_wtime()-tp3);
        };
        run_gpu();
    }

    for (int gpu = 0; gpu < n_GPU; ++gpu) {
        if (gpu_errors[gpu] != cudaSuccess) {
            fprintf(stderr, "PDS Barnes-Hut force calculation failed on GPU %d: %s\n",
                    gpu, cudaGetErrorString(gpu_errors[gpu]));
            ForceError = true;
            return gpu_errors[gpu];
        }
    }

#ifdef RANDOMIZE_BH
    #pragma omp parallel for schedule(static) num_threads(HOST_OMP_THREADS)
    for (int pp = 0; pp < N_total; ++pp) {
        int i = use_perm ? g_hperm[ID_min + pp] : ID_min + pp;
        double tangent[4], original[4];
        for (int k = 0; k < 4; ++k) tangent[k] = raw_force[4*(size_t)pp+k];
        pds_unrandomize_force(rotation, wrap_group[i], tangent, original);
#ifdef PDS_INTRINSIC
        for (int k = 0; k < 3; ++k) F[3*(size_t)(i-ID_min)+k] = (REAL)original[k+1];
#else
        double invOmega = 1.0/(1.0+(double)pds_q[4*(size_t)i]);
        for (int k = 0; k < 3; ++k)
            F[3*(size_t)(i-ID_min)+k] = (REAL)((original[k+1] -
                (double)pds_q[4*(size_t)i+k+1]*original[0]*invOmega)*invOmega);
#endif
    }
#else
    if(use_perm) {
        /*  F came back in Z-order; put it back in particle order. */
        static std::vector<REAL> Fs;
        size_t nf = 3*(size_t)N_total;
        if(Fs.size() < nf) Fs.resize(nf);
        #pragma omp parallel for schedule(static) num_threads(HOST_OMP_THREADS)
        for(int pp=0; pp<N_total; pp++) {
            int o = g_hperm[ID_min + pp] - ID_min;
            Fs[3*(size_t)o] = F[3*(size_t)pp];
            Fs[3*(size_t)o+1] = F[3*(size_t)pp+1];
            Fs[3*(size_t)o+2] = F[3*(size_t)pp+2];
        }
        memcpy(F, Fs.data(), nf*sizeof(REAL));
    }
#endif

    double omp_end_time = omp_get_wtime();
    printf("CUDA PDS tree force calculation finished on MPI task %i. Wall-clock time = %fs  [tree build %.4fs (%.0f%%)].\n",
           rank, omp_end_time - omp_start_time,
           t_build, 100.0*t_build/(omp_end_time - omp_start_time));
    return cudaStatus;
}
#endif /* USE_BH */

cudaError_t forces_pds_cuda(REAL* pds_q, REAL* F, int n_GPU, int ID_min, int ID_max)
{
    int mprocessors, GPU_ID, nthreads;
    int N_GPU, GPU_index_min;
    cudaError_t cudaStatus = cudaSuccess;

    int N_total = ID_max - ID_min + 1;
    double omp_start_time = omp_get_wtime();

    /* Ensure the I* group table is filled before copying it to the GPUs */
    pds_init();

    #pragma omp parallel num_threads(n_GPU) private(GPU_ID, mprocessors, nthreads, N_GPU, GPU_index_min)
    {
        GPU_ID = omp_get_thread_num();
        cudaSetDevice(GPU_ID);
        /* Copy I* group elements to constant memory. __constant__ symbols are
         * per-device, so this must run on every GPU, not just device 0. */
        cudaError_t cpyStatus = cudaMemcpyToSymbol(PDS_I_STAR_DEV, PDS_I_STAR, 120*4*sizeof(double));
        if(cpyStatus != cudaSuccess) {
            fprintf(stderr, "cudaMemcpyToSymbol PDS_I_STAR_DEV failed on GPU %i: %s\n", GPU_ID, cudaGetErrorString(cpyStatus));
            cudaStatus = cpyStatus;
        }
        cudaDeviceProp deviceProp;
        cudaGetDeviceProperties(&deviceProp, GPU_ID);
        mprocessors = deviceProp.multiProcessorCount;

        N_GPU = N_total / n_GPU;
        GPU_index_min = ID_min + GPU_ID * N_GPU;
        if(GPU_ID == n_GPU - 1) N_GPU = ID_max - GPU_index_min + 1;
        nthreads = 32 * mprocessors * BLOCKSIZE;

        /* Allocate and copy particle positions */
        REAL *dev_q = NULL, *dev_F = NULL, *dev_M = NULL, *dev_soft = NULL;

        cudaMalloc((void**)&dev_q,    4*N*(size_t)sizeof(REAL));
        cudaMalloc((void**)&dev_F,    3*N_GPU*(size_t)sizeof(REAL));
        cudaMalloc((void**)&dev_M,    N*(size_t)sizeof(REAL));
        cudaMalloc((void**)&dev_soft, N*(size_t)sizeof(REAL));

        cudaMemcpy(dev_q,    pds_q,        4*N*sizeof(REAL),   cudaMemcpyHostToDevice);
        cudaMemcpy(dev_M,    M,            N*sizeof(REAL),     cudaMemcpyHostToDevice);
        cudaMemcpy(dev_soft, SOFT_LENGTH,  N*sizeof(REAL),     cudaMemcpyHostToDevice);
        cudaMemset(dev_F, 0, 3*N_GPU*sizeof(REAL));

        /* Loop bound = per-GPU PARTICLE count N_GPU (not nthreads); see forces_pds_bh_cuda. */
        ForceKernel_pds<<<32*mprocessors, BLOCKSIZE>>>(
            N_GPU, N, dev_q, dev_F, IS_PERIODIC,
            dev_M, dev_soft, (double)PDS_R_CURV,
            GPU_index_min, GPU_index_min + N_GPU - 1);

        cudaDeviceSynchronize();

        cudaMemcpy(&F[3*(GPU_index_min - ID_min)], dev_F, 3*N_GPU*sizeof(REAL), cudaMemcpyDeviceToHost);

        cudaFree(dev_soft); cudaFree(dev_M);
        cudaFree(dev_F);    cudaFree(dev_q);
    }

    double omp_end_time = omp_get_wtime();
    printf("PDS force calculation finished on MPI task %i. Wall-clock time = %fs.\n", rank, omp_end_time - omp_start_time);
    return cudaStatus;
}

void forces_pds(REAL* pds_q, REAL* F, int ID_min, int ID_max)
{
#if defined(USE_BH)
    if (forces_pds_bh_cuda(pds_q, F, n_GPU, ID_min, ID_max) != cudaSuccess)
        MPI_Abort(MPI_COMM_WORLD, 1);
#else
    forces_pds_cuda(pds_q, F, n_GPU, ID_min, ID_max);
#endif
}

#endif /* POINCARE_DODECAHEDRAL */

void recalculate_softening()
{
	beta = ParticleRadi;
	if(COSMOLOGY ==1)
	{
		rho_part = M_min/(4.0*pi*pow(beta, 3.0) / 3.0);
	}
}

#if !defined(PERIODIC) && !defined(PERIODIC_Z) && !defined(POINCARE_DODECAHEDRAL) && !defined(USE_BH)
cudaError_t forces_cuda(REAL*x, REAL*F, int n_GPU, int ID_min, int ID_max) //Force calculation on GPU
{
	int i, j;
	int GPU_ID, nthreads;
	int N_GPU, GPU_index_min; //number of particles in this GPU, the first particles index
	cudaError_t cudaStatus;
	cudaStatus = cudaSuccess;
	double omp_start_time, omp_end_time, omp_gpu_end_time;
	REAL DE = (REAL) H0*H0*Omega_lambda;
	REAL *xx_tmp, *xy_tmp, *xz_tmp, *F_tmp;
	REAL *dev_xx= 0;
	REAL *dev_xy= 0;
	REAL *dev_xz= 0;
	REAL *dev_M = 0;
	REAL *dev_SOFT_LENGTH = 0; //v0.3.7.1
	REAL *dev_F = 0;

	// Get the number of CUDA devices.
	int numDevices;
	cudaGetDeviceCount(&numDevices);
	if(numDevices<n_GPU)
	{
		if(numDevices == 1)
			fprintf(stderr, "Error: MPI rank %i: Cannot allocate %i GPUs, because only one is available\n", rank, n_GPU);
		else
			fprintf(stderr, "Error: MPI rank %i: Cannot allocate %i GPUs, because only %i are available\n", rank, n_GPU, numDevices);
		n_GPU = numDevices;
		printf("Number of GPUs set to %i\n", n_GPU);
	}

	if(!(xx_tmp = (REAL*)malloc(N*sizeof(REAL))))
	{
		fprintf(stderr, "MPI task %i: failed to allocate memory for xx_tmp (for CUDA force canculation).\n", rank);
		exit(-2);
	}
	if(!(xy_tmp = (REAL*)malloc(N*sizeof(REAL))))
	{
		fprintf(stderr, "MPI task %i: failed to allocate memory for xy_tmp (for CUDA force canculation).\n", rank);
		exit(-2);
	}
	if(!(xz_tmp = (REAL*)malloc(N*sizeof(REAL))))
	{
		fprintf(stderr, "MPI task %i: failed to allocate memory for xz_tmp (for CUDA force canculation).\n", rank);
		exit(-2);
	}
	for(i = 0; i < N; i++)
	{
		xx_tmp[i] = x[3*i];
		xy_tmp[i] = x[3*i+1];
		xz_tmp[i] = x[3*i+2];
	}
	//timing
	omp_start_time = omp_get_wtime();
	//timing
	omp_set_dynamic(0);		// Explicitly disable dynamic teams
	omp_set_num_threads(n_GPU);	// Use n_GPU threads
#pragma omp parallel default(shared) private(GPU_ID, F_tmp, i, j, cudaStatus, N_GPU, GPU_index_min, nthreads, dev_xx, dev_xy, dev_xz, dev_M, dev_SOFT_LENGTH, dev_F, omp_gpu_end_time)
{
		#pragma omp critical
		{
		nthreads = omp_get_num_threads();
		GPU_ID = omp_get_thread_num(); //thread ID = GPU_ID
		}
		if(GPU_ID == 0)
		{
			N_GPU = (ID_max-ID_min+1)/n_GPU+(ID_max-ID_min+1)%n_GPU;
			GPU_index_min = ID_min;
		}
		else
		{
			N_GPU = (ID_max-ID_min+1)/n_GPU;
			GPU_index_min = ID_min + (ID_max-ID_min+1)%n_GPU+N_GPU*GPU_ID;
		}
		if(!(F_tmp = (REAL*)malloc(3 * N_GPU * sizeof(REAL))))
		{
			fprintf(stderr, "MPI task %i: failed to allocate memory for F_tmp (for CUDA force canculation).\n", rank);
			exit(-2);
		}
		for(i=0; i < N_GPU; i++)
		{
			for(j=0; j<3; j++)
			F_tmp[3*i + j] = 0.0f;
		}
		//Checking for the GPU
		if(GPU_ID == 0)
		{

			printf("MPI task %i: GPU force calculation.\n Number of GPUs: %i\n Number of OMP threads: %i\n Number of threads per GPU: %i\n", rank, n_GPU, nthreads, force_grid_size(N_GPU, DIRECT_BLOCKSIZE)*DIRECT_BLOCKSIZE);
		}
		cudaStatus = cudaSetDevice(GPU_ID); //selecting the GPU
		if (cudaStatus != cudaSuccess) {
			fprintf(stderr, "MPI rank %i: GPU%i: cudaSetDevice failed!  Do you have a CUDA-capable GPU installed?\n", rank, GPU_ID);
			ForceError = true;
			goto Error;
		}
		// Allocate GPU buffers for coordinate and mass vectors
		cudaStatus = cudaMalloc((void**)&dev_xx, N * sizeof(REAL));
		if (cudaStatus != cudaSuccess) {
			fprintf(stderr, "MPI rank %i: GPU%i: xx cudaMalloc failed!\n", rank, GPU_ID);
			ForceError = true;
			goto Error;
		}
		cudaStatus = cudaMalloc((void**)&dev_xy, N * sizeof(REAL));
		if (cudaStatus != cudaSuccess) {
			fprintf(stderr, "MPI rank %i: GPU%i: xy cudaMalloc failed!\n", rank, GPU_ID);
			ForceError = true;
			goto Error;
		}
		cudaStatus = cudaMalloc((void**)&dev_xz, N * sizeof(REAL));
		if (cudaStatus != cudaSuccess) {
                	fprintf(stderr, "MPI rank %i: GPU%i: xz cudaMalloc failed!\n", rank, GPU_ID);
			ForceError = true;
			goto Error;
		}
		cudaStatus = cudaMalloc((void**)&dev_M, N * sizeof(REAL));
		if (cudaStatus != cudaSuccess) {
			fprintf(stderr, "MPI rank %i: GPU%i: M cudaMalloc failed!\n", rank, GPU_ID);
			ForceError = true;
			goto Error;
		}
		// Allocate GPU buffers for the softening vector
		cudaStatus = cudaMalloc((void**)&dev_SOFT_LENGTH, N * sizeof(REAL)); //v0.3.7.1
                if (cudaStatus != cudaSuccess) {
                        fprintf(stderr, "MPI rank %i: GPU%i: SOFT_LENGTH cudaMalloc failed!\n", rank, GPU_ID);
			ForceError = true;
                        goto Error;
                }
		// Allocate GPU buffers for force vectors
		cudaStatus = cudaMalloc((void**)&dev_F, 3 * N_GPU * sizeof(REAL));
		if (cudaStatus != cudaSuccess) {
			fprintf(stderr, "MPI rank %i: GPU%i: F cudaMalloc failed!\n", rank, GPU_ID);
			ForceError = true;
			goto Error;
		}
		// Copy input vectors from host memory to GPU buffers.
		cudaStatus = cudaMemcpy(dev_xx, xx_tmp, N * sizeof(REAL), cudaMemcpyHostToDevice);
		if (cudaStatus != cudaSuccess) {
			fprintf(stderr, "MPI rank %i: GPU%i: cudaMemcpy xx in failed!\n", rank, GPU_ID);
			ForceError = true;
			goto Error;
		}
		cudaStatus = cudaMemcpy(dev_xy, xy_tmp, N * sizeof(REAL), cudaMemcpyHostToDevice);
		if (cudaStatus != cudaSuccess) {
			fprintf(stderr, "MPI rank %i: GPU%i: cudaMemcpy xy in failed!\n", rank, GPU_ID);
			ForceError = true;
			goto Error;
		}
		cudaStatus = cudaMemcpy(dev_xz, xz_tmp, N * sizeof(REAL), cudaMemcpyHostToDevice);
		if (cudaStatus != cudaSuccess) {
			fprintf(stderr, "MPI rank %i: GPU%i: cudaMemcpy xz in failed!\n", rank, GPU_ID);
			ForceError = true;
			goto Error;
		}
		cudaStatus = cudaMemcpy(dev_M, M, N * sizeof(REAL), cudaMemcpyHostToDevice);
		if (cudaStatus != cudaSuccess) {
			fprintf(stderr, "MPI rank %i: GPU%i: cudaMemcpy M in failed!\n", rank, GPU_ID);
			ForceError = true;
			goto Error;
		}
		cudaStatus = cudaMemcpy(dev_SOFT_LENGTH, SOFT_LENGTH, N * sizeof(REAL), cudaMemcpyHostToDevice); // v0.3.7.1
                if (cudaStatus != cudaSuccess) {
                        fprintf(stderr, "MPI rank %i: GPU%i: cudaMemcpy SOFT_LENGTH in failed!\n", rank, GPU_ID);
			ForceError = true;
                        goto Error;
                }
		cudaStatus = cudaMemcpy(dev_F, F_tmp, 3 * N_GPU * sizeof(REAL), cudaMemcpyHostToDevice);
		if (cudaStatus != cudaSuccess) {
			fprintf(stderr, "MPI rank %i: GPU%i: cudaMemcpy F in failed!\n", rank, GPU_ID);
			ForceError = true;
			goto Error;
		}
		printf("MPI task %i: GPU%i: ID_min = %i\tID_max = %i\n", rank, GPU_ID, GPU_index_min, GPU_index_min+N_GPU-1);
		// Launch a kernel on the GPU
		ForceKernel<<<force_grid_size(N_GPU, DIRECT_BLOCKSIZE), DIRECT_BLOCKSIZE>>>(N, dev_xx, dev_xy, dev_xz, dev_F, dev_M, dev_SOFT_LENGTH, mass_in_unit_sphere, DE, COSMOLOGY, COMOVING_INTEGRATION, GPU_index_min, GPU_index_min+N_GPU-1);
		// Check for any errors launching the kernel
		cudaStatus = cudaGetLastError();
		if (cudaStatus != cudaSuccess) {
			fprintf(stderr, "MPI rank %i: GPU%i: ForceKernel launch failed: %s\n", rank, GPU_ID, cudaGetErrorString(cudaStatus));
			ForceError = true;
			goto Error;
		}
		// cudaDeviceSynchronize waits for the kernel to finish, and returns
		// any errors encountered during the launch.
		cudaStatus = cudaDeviceSynchronize();
		if (cudaStatus != cudaSuccess) {
			fprintf(stderr, "MPI rank %i: GPU%i: cudaDeviceSynchronize returned error code %d after launching ForceKernel!\n", rank, GPU_ID, cudaStatus);
			ForceError = true;
			goto Error;
		}
		omp_gpu_end_time = omp_get_wtime();
		printf("MPI rank %i: GPU%i: ForceKernel execution time = %fs.\n", rank, GPU_ID, omp_gpu_end_time-omp_start_time);
		// Copy output vector from GPU buffer to host memory.
		cudaStatus = cudaMemcpy(F_tmp, dev_F, 3 * N_GPU * sizeof(REAL), cudaMemcpyDeviceToHost);
		if (cudaStatus != cudaSuccess) {
			fprintf(stderr, "MPI %i: GPU%i: cudaMemcpy F out failed!\n", rank, GPU_ID);
			ForceError = true;
			goto Error;
		}
		if(GPU_ID == 0)
		{
			for (i = 0; i < N_GPU; i++)
			{
				for (j = 0; j < 3; j++)
				{
					F[3*i+j] = F_tmp[(3 * i) + j];
				}
			}
		}
		else
		{
			for (i = GPU_index_min; i < GPU_index_min + N_GPU; i++)
			{
				for (j = 0; j < 3; j++)
				{
					F[3*(i-ID_min)+j] = F_tmp[3 * (i-GPU_index_min) + j];
				}
			}
		}
	free(F_tmp);
	Error:
		cudaFree(dev_xx);
		cudaFree(dev_xy);
		cudaFree(dev_xz);
		cudaFree(dev_M);
		cudaFree(dev_F);
		cudaFree(dev_SOFT_LENGTH);
		//cudaDeviceReset();

}
	free(xx_tmp);
	free(xy_tmp);
	free(xz_tmp);
	//timing
	omp_end_time = omp_get_wtime();
	//timing
	printf("Force calculation finished on MPI task %i. Force calculation wall-clock time = %fs.\n", rank, omp_end_time-omp_start_time);
	return cudaStatus;
}
#endif

#if defined(PERIODIC) && !defined(USE_BH)
cudaError_t forces_periodic_cuda(REAL*x, REAL*F, int n_GPU, int ID_min, int ID_max) //Force calculation with multiple images on GPU
{
	int i, j;
	int GPU_ID, nthreads;
	int N_GPU, GPU_index_min; //number of particles in this GPU, the first particles index
	cudaError_t cudaStatus;
	cudaStatus = cudaSuccess;
	double omp_start_time, omp_end_time, omp_gpu_end_time;
	REAL *xx_tmp, *xy_tmp, *xz_tmp, *F_tmp;
	REAL *dev_xx= 0;
	REAL *dev_xy= 0;
	REAL *dev_xz= 0;
	REAL *dev_M = 0;
	REAL *dev_SOFT_LENGTH = 0;
	REAL *dev_F = 0;
	REAL *dev_EwaldTable = 0;

	int numDevices;
	cudaGetDeviceCount(&numDevices);
	if(numDevices<n_GPU)
	{
		if(numDevices == 1)
			fprintf(stderr, "Error: MPI rank %i: Cannot allocate %i GPUs, because only one is available\n", rank, n_GPU);
		else
			fprintf(stderr, "Error: MPI rank %i: Cannot allocate %i GPUs, because only %i are available\n", rank, n_GPU, numDevices);
		n_GPU = numDevices;
		printf("Number of GPUs set to %i\n", n_GPU);
	}

	//Converting the Nx3 matrix to 3Nx1 vector.
	if(!(xx_tmp = (REAL*)malloc(N*sizeof(REAL))))
	{
		fprintf(stderr, "MPI task %i: failed to allocate memory for xx_tmp (for CUDA force canculation).\n", rank);
		exit(-2);
	}
	if(!(xy_tmp = (REAL*)malloc(N*sizeof(REAL))))
	{
		fprintf(stderr, "MPI task %i: failed to allocate memory for xx_tmp (for CUDA force canculation).\n", rank);
		exit(-2);
	}
	if(!(xz_tmp = (REAL*)malloc(N*sizeof(REAL))))
	{
		fprintf(stderr, "MPI task %i: failed to allocate memory for xx_tmp (for CUDA force canculation).\n", rank);
		exit(-2);
	}
	for(i = 0; i < N; i++)
	{
		xx_tmp[i] = x[3*i];
		xy_tmp[i] = x[3*i+1];
		xz_tmp[i] = x[3*i+2];
	}
	//timing
	omp_start_time = omp_get_wtime();
        //timing
	omp_set_dynamic(0);             // Explicitly disable dynamic teams
	omp_set_num_threads(n_GPU);     // Use n_GPU threads
#pragma omp parallel default(shared) private(GPU_ID, F_tmp, i, j, cudaStatus, N_GPU, GPU_index_min, nthreads, dev_xx, dev_xy, dev_xz, dev_M, dev_F, dev_SOFT_LENGTH, omp_gpu_end_time)
{
		#pragma omp critical
		{
		nthreads = omp_get_num_threads();
		GPU_ID = omp_get_thread_num(); //thread ID = GPU_ID
		}
		if(GPU_ID == 0)
		{
			N_GPU = (ID_max-ID_min+1)/n_GPU+(ID_max-ID_min+1)%n_GPU;
			GPU_index_min = ID_min;
		}
		else
		{
			N_GPU = (ID_max-ID_min+1)/n_GPU;
			GPU_index_min = ID_min + (ID_max-ID_min+1)%n_GPU+N_GPU*GPU_ID;
		}
		F_tmp = (REAL*)malloc(3 * N_GPU * sizeof(REAL));
		for(i=0; i < N_GPU; i++)
		{
			for(j=0; j<3; j++)
				F_tmp[3*i + j] = 0.0f;
		}
		//Checking for the GPU
		if(GPU_ID == 0)
		{
			if(IS_PERIODIC == 1)
				printf("MPI task %i: GPU force calculation (quasi-periodic).\n Number of GPUs: %i\n Number of OMP threads: %i\n Number of threads per GPU: %i\n", rank, n_GPU, nthreads, force_grid_size(N_GPU, DIRECT_BLOCKSIZE)*DIRECT_BLOCKSIZE);
			else
				printf("MPI task %i: GPU force calculation (fully periodic with Ewald correction).\n Number of GPUs: %i\n Number of OMP threads: %i\n Number of threads per GPU: %i\n", rank, n_GPU, nthreads, force_grid_size(N_GPU, DIRECT_BLOCKSIZE)*DIRECT_BLOCKSIZE);
		}
		cudaStatus = cudaSetDevice(GPU_ID); //selecting GPU
		if (cudaStatus != cudaSuccess) {
			fprintf(stderr, "MPI rank %i: GPU%i: cudaSetDevice failed!  Do you have a CUDA-capable GPU installed?\n", rank, GPU_ID);
			ForceError = true;
			goto Error;
		}
		// Allocate GPU buffers for coordinate and mass vectors
		cudaStatus = cudaMalloc((void**)&dev_xx, N * sizeof(REAL));
		if (cudaStatus != cudaSuccess) {
			fprintf(stderr, "MPI rank %i: GPU%i: xx cudaMalloc failed!\n", rank, GPU_ID);
			ForceError = true;
			goto Error;
		}
		cudaStatus = cudaMalloc((void**)&dev_xy, N * sizeof(REAL));
		if (cudaStatus != cudaSuccess) {
			fprintf(stderr, "MPI rank %i: GPU%i: xy cudaMalloc failed!\n", rank, GPU_ID);
			ForceError = true;
			goto Error;
		}
		cudaStatus = cudaMalloc((void**)&dev_xz, N * sizeof(REAL));
		if (cudaStatus != cudaSuccess) {
			fprintf(stderr, "MPI rank %i: GPU%i: xz cudaMalloc failed!\n", rank, GPU_ID);
			ForceError = true;
			goto Error;
		}
		cudaStatus = cudaMalloc((void**)&dev_M, N * sizeof(REAL));
		if (cudaStatus != cudaSuccess) {
			fprintf(stderr, "MPI rank %i: GPU%i: M cudaMalloc failed!\n", rank, GPU_ID);
			ForceError = true;
			goto Error;
		}
		// Allocate GPU buffers for the softening vector
		cudaStatus = cudaMalloc((void**)&dev_SOFT_LENGTH, N * sizeof(REAL)); //v0.3.7.1
		if (cudaStatus != cudaSuccess) {
			fprintf(stderr, "MPI rank %i: GPU%i: SOFT_LENGTH cudaMalloc failed!\n", rank, GPU_ID);
			ForceError = true;
			goto Error;
		}
		// Allocate GPU buffers for force vectors
		cudaStatus = cudaMalloc((void**)&dev_F, 3 * N_GPU * sizeof(REAL));
		if (cudaStatus != cudaSuccess) {
			fprintf(stderr, "MPI rank %i: GPU%i: F cudaMalloc failed!\n", rank, GPU_ID);
			ForceError = true;
			goto Error;
		}
		// Allocate GPU buffers for Ewald lookup table
		cudaStatus = cudaMalloc((void**)&dev_EwaldTable, N_EWALD_FORCE_GRID * N_EWALD_FORCE_GRID * N_EWALD_FORCE_GRID * 3 * sizeof(REAL));
		if (cudaStatus != cudaSuccess) {
			fprintf(stderr, "MPI rank %i: GPU%i: EwaldTable cudaMalloc failed!\n", rank, GPU_ID);
			ForceError = true;
			goto Error;
		}
		// Copy input vectors from host memory to GPU buffers.
		cudaStatus = cudaMemcpy(dev_xx, xx_tmp, N * sizeof(REAL), cudaMemcpyHostToDevice);
		if (cudaStatus != cudaSuccess) {
			fprintf(stderr, "MPI rank %i: GPU%i: cudaMemcpy xx in failed!\n", rank, GPU_ID);
			ForceError = true;
			goto Error;
		}
		cudaStatus = cudaMemcpy(dev_xy, xy_tmp, N * sizeof(REAL), cudaMemcpyHostToDevice);
		if (cudaStatus != cudaSuccess) {
			fprintf(stderr, "MPI rank %i: GPU%i: cudaMemcpy xy in failed!\n", rank, GPU_ID);
			ForceError = true;
			goto Error;
		}
		cudaStatus = cudaMemcpy(dev_xz, xz_tmp, N * sizeof(REAL), cudaMemcpyHostToDevice);
		if (cudaStatus != cudaSuccess) {
			fprintf(stderr, "MPI rank %i: GPU%i: cudaMemcpy xz in failed!\n", rank, GPU_ID);
			ForceError = true;
			goto Error;
		}
		cudaStatus = cudaMemcpy(dev_M, M, N * sizeof(REAL), cudaMemcpyHostToDevice);
		if (cudaStatus != cudaSuccess) {
			fprintf(stderr, "MPI rank %i: GPU%i: cudaMemcpy M in failed!\n", rank, GPU_ID);
			ForceError = true;
			goto Error;
		}
		cudaStatus = cudaMemcpy(dev_SOFT_LENGTH, SOFT_LENGTH, N * sizeof(REAL), cudaMemcpyHostToDevice);
		if (cudaStatus != cudaSuccess) {
			fprintf(stderr, "MPI rank %i: GPU%i: cudaMemcpy SOFT_LENGTH in failed!\n", rank, GPU_ID);
			ForceError = true;
			goto Error;
		}
		cudaStatus = cudaMemcpy(dev_F, F_tmp, 3 * N_GPU * sizeof(REAL), cudaMemcpyHostToDevice);
		if (cudaStatus != cudaSuccess) {
			fprintf(stderr, "MPI rank %i: GPU%i: cudaMemcpy F in failed!\n", rank, GPU_ID);
			ForceError = true;
			goto Error;
		}
		// Copy Ewald lookup table to GPU
		cudaStatus = cudaMemcpy(dev_EwaldTable, T3_EWALD_FORCE_TABLE, N_EWALD_FORCE_GRID * N_EWALD_FORCE_GRID * N_EWALD_FORCE_GRID * 3 * sizeof(REAL), cudaMemcpyHostToDevice);
		if (cudaStatus != cudaSuccess) {
			fprintf(stderr, "MPI rank %i: GPU%i: cudaMemcpy EwaldTable in failed!\n", rank, GPU_ID);
			ForceError = true;
			goto Error;
		}
		printf("MPI task %i: GPU%i: ID_min = %i\tID_max = %i\n", rank, GPU_ID, GPU_index_min, GPU_index_min+N_GPU-1);
		// Launch a kernel on the GPU with one thread for each element.
		ForceKernel_periodic<<<force_grid_size(N_GPU, DIRECT_BLOCKSIZE), DIRECT_BLOCKSIZE>>>(N, dev_xx, dev_xy, dev_xz, dev_F, IS_PERIODIC, dev_M, dev_SOFT_LENGTH, L, dev_EwaldTable, N_EWALD_FORCE_GRID, GPU_index_min, GPU_index_min+N_GPU-1);

		// Check for any errors launching the kernel
		cudaStatus = cudaGetLastError();
		if (cudaStatus != cudaSuccess) {
			fprintf(stderr, "MPI rank %i: GPU%i: ForceKernel_periodic launch failed: %s\n", rank, GPU_ID, cudaGetErrorString(cudaStatus));
			ForceError = true;
			goto Error;
		}
		// cudaDeviceSynchronize waits for the kernel to finish, and returns
		// any errors encountered during the launch.
		cudaStatus = cudaDeviceSynchronize();
		if (cudaStatus != cudaSuccess) {
			fprintf(stderr, "MPI rank %i: GPU%i: cudaDeviceSynchronize returned error code %d after launching ForceKernel_periodic!\n", rank, GPU_ID, cudaStatus);
			ForceError = true;
			goto Error;
		}
		omp_gpu_end_time = omp_get_wtime();
		printf("MPI rank %i: GPU%i: ForceKernel_periodic execution time = %fs.\n", rank, GPU_ID, omp_gpu_end_time-omp_start_time);
		// Copy output vector from GPU buffer to host memory.
		cudaStatus = cudaMemcpy(F_tmp, dev_F, 3 * N_GPU * sizeof(REAL), cudaMemcpyDeviceToHost);
		if (cudaStatus != cudaSuccess) {
			fprintf(stderr, "MPI rank %i: GPU%i: cudaMemcpy out failed!\n", rank, GPU_ID);
			ForceError = true;
			goto Error;
		}
		if(GPU_ID == 0)
		{
			for (i = 0; i < N_GPU; i++)
			{
				for (j = 0; j < 3; j++)
				{
					F[3*i+j] = F_tmp[(3 * i) + j];
				}
			}
		}
		else
		{
			for (i = GPU_index_min; i < GPU_index_min + N_GPU; i++)
			{
				for (j = 0; j < 3; j++)
				{
					F[3*(i-ID_min)+j] = F_tmp[3 * (i-GPU_index_min) + j];
				}
			}
		}
		free(F_tmp);
	Error:
		cudaFree(dev_xx);
		cudaFree(dev_xy);
		cudaFree(dev_xz);
		cudaFree(dev_M);
		cudaFree(dev_F);
		cudaFree(dev_SOFT_LENGTH);
		//Free Ewald lookup table
		cudaFree(dev_EwaldTable);
		//cudaDeviceReset();
}
	free(xx_tmp);
	free(xy_tmp);
	free(xz_tmp);
	//timing
	omp_end_time = omp_get_wtime();
	//timing
	printf("Force calculation finished on MPI task %i. Force calculation wall-clock time = %fs.\n", rank, omp_end_time-omp_start_time);
	return cudaStatus;
}
#endif

#if defined(PERIODIC_Z) && !defined(USE_BH)
cudaError_t forces_periodic_z_cuda(REAL*x, REAL*F, int n_GPU, int ID_min, int ID_max) //Force calculation with z-periodic boundaries on GPU
{
    int i, j;
    int GPU_ID, nthreads;
    int N_GPU, GPU_index_min; //number of particles in this GPU, the first particles index
    cudaError_t cudaStatus;
    cudaStatus = cudaSuccess;
    double omp_start_time, omp_end_time, omp_gpu_end_time;
    REAL DE = (REAL) H0*H0*Omega_lambda;
    REAL *xx_tmp, *xy_tmp, *xz_tmp, *F_tmp;
	REAL *dev_RADIAL_FORCE_TABLE = 0;
    REAL *dev_xx= 0;
    REAL *dev_xy= 0;
    REAL *dev_xz= 0;
    REAL *dev_M = 0;
    REAL *dev_SOFT_LENGTH = 0;
    REAL *dev_F = 0;

    // Get the number of CUDA devices
    int numDevices;
    cudaGetDeviceCount(&numDevices);
    if(numDevices<n_GPU)
    {
        if(numDevices == 1)
            fprintf(stderr, "Error: MPI rank %i: Cannot allocate %i GPUs, because only one is available\n", rank, n_GPU);
        else
            fprintf(stderr, "Error: MPI rank %i: Cannot allocate %i GPUs, because only %i are available\n", rank, n_GPU, numDevices);
        n_GPU = numDevices;
        printf("Number of GPUs set to %i\n", n_GPU);
    }

    // Converting the Nx3 matrix to 3 Nx1 vectors for more efficient GPU processing
    if(!(xx_tmp = (REAL*)malloc(N*sizeof(REAL))))
    {
        fprintf(stderr, "MPI task %i: failed to allocate memory for xx_tmp (for CUDA force calculation).\n", rank);
        exit(-2);
    }
    if(!(xy_tmp = (REAL*)malloc(N*sizeof(REAL))))
    {
        fprintf(stderr, "MPI task %i: failed to allocate memory for xy_tmp (for CUDA force calculation).\n", rank);
        exit(-2);
    }
    if(!(xz_tmp = (REAL*)malloc(N*sizeof(REAL))))
    {
        fprintf(stderr, "MPI task %i: failed to allocate memory for xz_tmp (for CUDA force calculation).\n", rank);
        exit(-2);
    }
    
    for(i = 0; i < N; i++)
    {
        xx_tmp[i] = x[3*i];
        xy_tmp[i] = x[3*i+1];
        xz_tmp[i] = x[3*i+2];
    }
    
    //timing
    omp_start_time = omp_get_wtime();
    //timing
    
    omp_set_dynamic(0);             // Explicitly disable dynamic teams
    omp_set_num_threads(n_GPU);     // Use n_GPU threads
    
#pragma omp parallel default(shared) private(GPU_ID, F_tmp, i, j, cudaStatus, N_GPU, GPU_index_min, nthreads, dev_xx, dev_xy, dev_xz, dev_M, dev_F, dev_SOFT_LENGTH, dev_RADIAL_FORCE_TABLE, omp_gpu_end_time)
    {
		double omp_local_start_time = omp_get_wtime(); // Thread-specific start
		#if !defined(PERIODIC_Z_NOLOOKUP)
			REAL *dev_S1R2_EwaldTable = 0;
		#endif
        #pragma omp critical
        {
            nthreads = omp_get_num_threads();
            GPU_ID = omp_get_thread_num(); // thread ID = GPU_ID
        }
        
        // Distribute work across GPUs
        if(GPU_ID == 0)
        {
            N_GPU = (ID_max-ID_min+1)/n_GPU+(ID_max-ID_min+1)%n_GPU;
            GPU_index_min = ID_min;
        }
        else
        {
            N_GPU = (ID_max-ID_min+1)/n_GPU;
            GPU_index_min = ID_min + (ID_max-ID_min+1)%n_GPU+N_GPU*GPU_ID;
        }
        
        // Allocate memory for local force calculations
        if(!(F_tmp = (REAL*)malloc(3 * N_GPU * sizeof(REAL))))
        {
            fprintf(stderr, "MPI task %i: failed to allocate memory for F_tmp (for CUDA force calculation).\n", rank);
            exit(-2);
        }
        
        for(i=0; i < N_GPU; i++)
        {
            for(j=0; j<3; j++)
                F_tmp[3*i + j] = 0.0f;
        }
        
        if(GPU_ID == 0)
        {
            printf("MPI task %i: GPU force calculation (z-periodic).\n Number of GPUs: %i\n Number of OMP threads: %i\n Number of threads per GPU: %i\n", 
                   rank, n_GPU, nthreads, force_grid_size(N_GPU, DIRECT_BLOCKSIZE)*DIRECT_BLOCKSIZE);
        }
        
        // Select GPU device
        cudaStatus = cudaSetDevice(GPU_ID);
        if (cudaStatus != cudaSuccess) {
            fprintf(stderr, "MPI rank %i: GPU%i: cudaSetDevice failed! Do you have a CUDA-capable GPU installed?\n", rank, GPU_ID);
            ForceError = true;
            goto Error;
        }
        
        // Allocate GPU memory for all data
        cudaStatus = cudaMalloc((void**)&dev_xx, N * sizeof(REAL));
        if (cudaStatus != cudaSuccess) {
            fprintf(stderr, "MPI rank %i: GPU%i: xx cudaMalloc failed!\n", rank, GPU_ID);
            ForceError = true;
            goto Error;
        }
        
        cudaStatus = cudaMalloc((void**)&dev_xy, N * sizeof(REAL));
        if (cudaStatus != cudaSuccess) {
            fprintf(stderr, "MPI rank %i: GPU%i: xy cudaMalloc failed!\n", rank, GPU_ID);
            ForceError = true;
            goto Error;
        }
        
        cudaStatus = cudaMalloc((void**)&dev_xz, N * sizeof(REAL));
        if (cudaStatus != cudaSuccess) {
            fprintf(stderr, "MPI rank %i: GPU%i: xz cudaMalloc failed!\n", rank, GPU_ID);
            ForceError = true;
            goto Error;
        }
        
        cudaStatus = cudaMalloc((void**)&dev_M, N * sizeof(REAL));
        if (cudaStatus != cudaSuccess) {
            fprintf(stderr, "MPI rank %i: GPU%i: M cudaMalloc failed!\n", rank, GPU_ID);
            ForceError = true;
            goto Error;
        }
        
        // Allocate GPU buffers for the softening vector
        cudaStatus = cudaMalloc((void**)&dev_SOFT_LENGTH, N * sizeof(REAL));
        if (cudaStatus != cudaSuccess) {
            fprintf(stderr, "MPI rank %i: GPU%i: SOFT_LENGTH cudaMalloc failed!\n", rank, GPU_ID);
            ForceError = true;
            goto Error;
        }

		// Allocate GPU memory for the radial force lookup table
		cudaStatus = cudaMalloc((void**)&dev_RADIAL_FORCE_TABLE, RADIAL_FORCE_TABLE_SIZE * sizeof(REAL));
		if (cudaStatus != cudaSuccess) {
			fprintf(stderr, "MPI rank %i: GPU%i: SOFT_LENGTH cudaMalloc failed!\n", rank, GPU_ID);
			ForceError = true;
			goto Error;
		}
		#if !defined(PERIODIC_Z_NOLOOKUP)
			// Allocate GPU memory for S1R2 Ewald lookup table [2 components on a Nrho x Nz grid]
			cudaStatus = cudaMalloc((void**)&dev_S1R2_EwaldTable, 2 * Nrho_EWALD_FORCE_GRID * Nz_EWALD_FORCE_GRID * sizeof(REAL));
			if (cudaStatus != cudaSuccess) {
				fprintf(stderr, "MPI rank %i: GPU%i: S1R2_EwaldTable cudaMalloc failed!\n", rank, GPU_ID);
				ForceError = true;
				goto Error;
			}
		#endif
        // Allocate GPU buffers for force vectors
        cudaStatus = cudaMalloc((void**)&dev_F, 3 * N_GPU * sizeof(REAL));
        if (cudaStatus != cudaSuccess) {
            fprintf(stderr, "MPI rank %i: GPU%i: F cudaMalloc failed!\n", rank, GPU_ID);
            ForceError = true;
            goto Error;
		}
        
        // Copy input vectors from host memory to GPU buffers.
        cudaStatus = cudaMemcpy(dev_xx, xx_tmp, N * sizeof(REAL), cudaMemcpyHostToDevice);
        if (cudaStatus != cudaSuccess) {
            fprintf(stderr, "MPI rank %i: GPU%i: cudaMemcpy xx in failed!\n", rank, GPU_ID);
            ForceError = true;
            goto Error;
        }
        
        cudaStatus = cudaMemcpy(dev_xy, xy_tmp, N * sizeof(REAL), cudaMemcpyHostToDevice);
        if (cudaStatus != cudaSuccess) {
            fprintf(stderr, "MPI rank %i: GPU%i: cudaMemcpy xy in failed!\n", rank, GPU_ID);
            ForceError = true;
            goto Error;
        }
        
        cudaStatus = cudaMemcpy(dev_xz, xz_tmp, N * sizeof(REAL), cudaMemcpyHostToDevice);
        if (cudaStatus != cudaSuccess) {
            fprintf(stderr, "MPI rank %i: GPU%i: cudaMemcpy xz in failed!\n", rank, GPU_ID);
            ForceError = true;
            goto Error;
        }
        
        cudaStatus = cudaMemcpy(dev_M, M, N * sizeof(REAL), cudaMemcpyHostToDevice);
        if (cudaStatus != cudaSuccess) {
            fprintf(stderr, "MPI rank %i: GPU%i: cudaMemcpy M in failed!\n", rank, GPU_ID);
            ForceError = true;
            goto Error;
        }
        
        cudaStatus = cudaMemcpy(dev_SOFT_LENGTH, SOFT_LENGTH, N * sizeof(REAL), cudaMemcpyHostToDevice);
        if (cudaStatus != cudaSuccess) {
            fprintf(stderr, "MPI rank %i: GPU%i: cudaMemcpy SOFT_LENGTH in failed!\n", rank, GPU_ID);
            ForceError = true;
            goto Error;
        }

		// Copy radial force lookup table to GPU
		cudaStatus = cudaMemcpy(dev_RADIAL_FORCE_TABLE, RADIAL_FORCE_TABLE, RADIAL_FORCE_TABLE_SIZE * sizeof(REAL), cudaMemcpyHostToDevice);
		if (cudaStatus != cudaSuccess) {
			fprintf(stderr, "MPI rank %i: GPU%i: cudaMemcpy SOFT_LENGTH in failed!\n", rank, GPU_ID);
			ForceError = true;
			goto Error;
		}
		#if !defined(PERIODIC_Z_NOLOOKUP)
			// Copy S1R2 Ewald lookup table to GPU [2 components on a Nrho x Nz grid]
			cudaStatus = cudaMemcpy(dev_S1R2_EwaldTable, S1R2_EWALD_FORCE_TABLE, 2 * Nrho_EWALD_FORCE_GRID * Nz_EWALD_FORCE_GRID * sizeof(REAL), cudaMemcpyHostToDevice);
			if (cudaStatus != cudaSuccess) {
				fprintf(stderr, "MPI rank %i: GPU%i: cudaMemcpy S1R2_EwaldTable in failed!\n", rank, GPU_ID);
				ForceError = true;
				goto Error;
			}
		#endif
        
        cudaStatus = cudaMemcpy(dev_F, F_tmp, 3 * N_GPU * sizeof(REAL), cudaMemcpyHostToDevice);
        if (cudaStatus != cudaSuccess) {
            fprintf(stderr, "MPI rank %i: GPU%i: cudaMemcpy F in failed!\n", rank, GPU_ID);
            ForceError = true;
            goto Error;
        }
        
        printf("MPI task %i: GPU%i: ID_min = %i\tID_max = %i\n", rank, GPU_ID, GPU_index_min, GPU_index_min+N_GPU-1);
        
        // Launch a kernel on the GPU
		#ifdef PERIODIC_Z_NOLOOKUP
        ForceKernel_periodic_z<<<force_grid_size(N_GPU, DIRECT_BLOCKSIZE), DIRECT_BLOCKSIZE>>>(N, dev_xx, dev_xy, dev_xz, dev_F,
                                                            IS_PERIODIC, dev_M, dev_SOFT_LENGTH, L, Rsim, 
                                                            mass_in_unit_sphere, dev_RADIAL_FORCE_TABLE, RADIAL_FORCE_TABLE_SIZE, DE, COSMOLOGY, COMOVING_INTEGRATION,
                                                            GPU_index_min, GPU_index_min+N_GPU-1);
        #else
		ForceKernel_periodic_z<<<force_grid_size(N_GPU, DIRECT_BLOCKSIZE), DIRECT_BLOCKSIZE>>>(N, dev_xx, dev_xy, dev_xz, dev_F,
															IS_PERIODIC, dev_M, dev_SOFT_LENGTH, L, Rsim, 
															mass_in_unit_sphere, dev_RADIAL_FORCE_TABLE, RADIAL_FORCE_TABLE_SIZE, dev_S1R2_EwaldTable, Nrho_EWALD_FORCE_GRID, Nz_EWALD_FORCE_GRID, DE, COSMOLOGY, COMOVING_INTEGRATION,
															GPU_index_min, GPU_index_min+N_GPU-1);
		#endif
        // Check for any errors launching the kernel
        cudaStatus = cudaGetLastError();
        if (cudaStatus != cudaSuccess) {
            fprintf(stderr, "MPI rank %i: GPU%i: ForceKernel_periodic_z launch failed: %s\n", rank, GPU_ID, cudaGetErrorString(cudaStatus));
            ForceError = true;
            goto Error;
        }
        
        // cudaDeviceSynchronize waits for the kernel to finish, and returns
        // any errors encountered during the launch.
        cudaStatus = cudaDeviceSynchronize();
        if (cudaStatus != cudaSuccess) {
            fprintf(stderr, "MPI rank %i: GPU%i: cudaDeviceSynchronize returned error code %d after launching ForceKernel_periodic_z!\n", rank, GPU_ID, cudaStatus);
            ForceError = true;
            goto Error;
        }
		omp_gpu_end_time = omp_get_wtime();
		printf("MPI rank %i: GPU%i: ForceKernel_periodic_z execution time = %fs.\n", rank, GPU_ID, omp_gpu_end_time-omp_local_start_time);
        
        // Copy output vector from GPU buffer to host memory.
        cudaStatus = cudaMemcpy(F_tmp, dev_F, 3 * N_GPU * sizeof(REAL), cudaMemcpyDeviceToHost);
        if (cudaStatus != cudaSuccess) {
            fprintf(stderr, "MPI rank %i: GPU%i: cudaMemcpy F out failed!\n", rank, GPU_ID);
            ForceError = true;
            goto Error;
        }
        
        // Copy forces back to the main array
        if(GPU_ID == 0)
        {
            for (i = 0; i < N_GPU; i++)
            {
                for (j = 0; j < 3; j++)
                {
                    F[3*i+j] = F_tmp[(3 * i) + j];
                }
            }
        }
        else
        {
            for (i = GPU_index_min; i < GPU_index_min + N_GPU; i++)
            {
                for (j = 0; j < 3; j++)
                {
                    F[3*(i-ID_min)+j] = F_tmp[3 * (i-GPU_index_min) + j];
                }
            }
        }
        
        free(F_tmp);
        
    Error:
		cudaFree(dev_xx);
		cudaFree(dev_xy);
		cudaFree(dev_xz);
		cudaFree(dev_M);
		cudaFree(dev_F);
		cudaFree(dev_SOFT_LENGTH);
		cudaFree(dev_RADIAL_FORCE_TABLE);
		#if !defined(PERIODIC_Z_NOLOOKUP)
			cudaFree(dev_S1R2_EwaldTable);
		#endif
		//cudaDeviceReset();
    }
    
    free(xx_tmp);
    free(xy_tmp);
    free(xz_tmp);
    
    //timing
    omp_end_time = omp_get_wtime();
    //timing
    printf("Z-periodic force calculation finished on MPI task %i. Force calculation wall-clock time = %fs.\n", rank, omp_end_time-omp_start_time);
    return cudaStatus;
}
#endif