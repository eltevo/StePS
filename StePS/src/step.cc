/********************************************************************************/
/*  StePS - STEreographically Projected cosmological Simulations                */
/*    Copyright (C) 2017-2025 Gabor Racz, Balazs Pal                            */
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
#include "mpi.h"
#include "global_variables.h"
#ifdef POINCARE_DODECAHEDRAL
#include "pds_group.h"
#endif

//This file describe one simulation timestep
//We use KDK integrator for the N-body simulation

void forces(REAL* x, REAL* F, int ID_min, int ID_max);
void forces_periodic(REAL* x, REAL*F, int ID_min, int ID_max);
void forces_periodic_z(REAL* x, REAL* F, int ID_min, int ID_max);
#ifdef POINCARE_DODECAHEDRAL
void forces_pds(REAL* pds_q, REAL* F, int ID_min, int ID_max);
#endif
void redistribute_workload(double *mpi_time_array, int numtasks, int N, int **mpi_particle_range);
void BCAST_MPI_particle_ranges();

#ifdef GLASS_MAKING
void Log_write_glass(REAL F_mean, REAL Fmax, REAL A_mean, REAL A_max, REAL dmean, REAL dmax, REAL V_mean, REAL V_max);
#endif

#ifdef POINCARE_DODECAHEDRAL
//Wrap the initial conditions into the PDS fundamental domain and back-project.
//Transform the stereographic velocity whenever the wrapping group element is non-trivial.
//Must be called on rank 0 BEFORE the initial force calculation, so the first
//forces are computed on wrapped positions; the caller broadcasts x and PDS_Q afterwards.
void pds_wrap_ic()
{
	int i,k;
	double R  = (double)PDS_R_CURV;
	double R2 = R * R;
	if(PDS_Q_FROM_IC)
		printf("\tUsing the quaternions supplied by the IC (/PartType1/Quaternions).\n");
	for(i=0;i<N;i++)
	{
		double q_in[4];
		if(PDS_Q_FROM_IC)
		{
			// The IC supplied native S^3 coordinates: wrap THOSE.  Rebuilding q from
			// x[] instead would round-trip through the stereographic chart and discard
			// the precision the IC carried (and, for a particle near the antipode,
			// the chart is badly conditioned).  x[] is re-derived from q below, so it
			// stays exactly consistent with the quaternion we actually integrate.
			double nrm = 0.0;
			for(k=0;k<4;k++) { q_in[k] = (double)PDS_Q[4*i+k]; nrm += q_in[k]*q_in[k]; }
			nrm = sqrt(nrm);
			if(nrm > 0.0) for(k=0;k<4;k++) q_in[k] /= nrm;
		}
		else
		{
			double cx = (double)x[3*i];
			double cy = (double)x[3*i+1];
			double cz = (double)x[3*i+2];
			double r2    = cx*cx + cy*cy + cz*cz;
			double denom = R2 + r2;
			q_in[0] = (R2 - r2)/denom;
			q_in[1] = 2.0*R*cx/denom;
			q_in[2] = 2.0*R*cy/denom;
			q_in[3] = 2.0*R*cz/denom;
		}
		// stereographic image of q_in — the frame the IC velocity is expressed in
		double inv_1pq0_in = 1.0 / (1.0 + q_in[0]);
		double cx = R * q_in[1] * inv_1pq0_in;
		double cy = R * q_in[2] * inv_1pq0_in;
		double cz = R * q_in[3] * inv_1pq0_in;
		double q_out[4];
		pds_wrap(q_in, q_out);
		for(k=0;k<4;k++) PDS_Q[4*i+k] = (REAL)q_out[k];
		double inv_1pq0 = 1.0 / (1.0 + q_out[0]);
		double xo0 = R * q_out[1] * inv_1pq0;
		double xo1 = R * q_out[2] * inv_1pq0;
		double xo2 = R * q_out[3] * inv_1pq0;
		if(!pds_quat_same(q_in, q_out))
		{
			// Particle was outside the fundamental domain: rotate velocity
			// to match the new stereographic frame.
			double x_in[3]  = {cx,  cy,  cz};
			double x_out[3] = {xo0, xo1, xo2};
			double vel[3]   = {(double)v[3*i], (double)v[3*i+1], (double)v[3*i+2]};
			pds_stereo_vel_transform(q_in, q_out, x_in, x_out, vel, R);
			v[3*i]   = (REAL)vel[0];
			v[3*i+1] = (REAL)vel[1];
			v[3*i+2] = (REAL)vel[2];
		}
		x[3*i]   = (REAL)xo0;
		x[3*i+1] = (REAL)xo1;
		x[3*i+2] = (REAL)xo2;
	}
#ifdef PDS_INTRINSIC
	//Seed the canonical tangent velocities from the (already wrapped) stereographic
	//state.  From here on (PDS_Q, PDS_U) is the state and x[]/v[] are derived.
	for(i=0;i<N;i++)
	{
		double q[4]; for(k=0;k<4;k++) q[k] = (double)PDS_Q[4*i+k];
		double xs[3] = {(double)x[3*i], (double)x[3*i+1], (double)x[3*i+2]};
		double vs[3] = {(double)v[3*i], (double)v[3*i+1], (double)v[3*i+2]};
		double U[4];
		pds_tangent_from_stereo_vel(xs, vs, R, U);
		pds_project_tangent(q, U);
		#ifdef GLASS_MAKING
			for(k=0;k<4;k++) U[k] = 0.0;   //glass runs start from rest
		#endif
		for(k=0;k<4;k++) PDS_U[4*i+k] = (REAL)U[k];
	}
	printf("\tIntrinsic S^3 integrator: seeded %i tangent velocities.\n", N);
#endif
}

#ifdef PDS_INTRINSIC
//Refresh the derived stereographic buffers x[] and v[] from the canonical (q, U).
//Must run before every octree build, force call and snapshot write, because those
//consumers all read x[] (and the output writes v[]).
void pds_sync_stereo_for_output()
{
	int i,k;
	double R = (double)PDS_R_CURV;
	for(i=0;i<N;i++)
	{
		double q[4]; for(k=0;k<4;k++) q[k] = (double)PDS_Q[4*i+k];
		double U[4]; for(k=0;k<4;k++) U[k] = (double)PDS_U[4*i+k];
		double s = 1.0/(1.0 + q[0]);
		double xs[3] = {R*q[1]*s, R*q[2]*s, R*q[3]*s};
		double vs[3];
		pds_stereo_vel_from_tangent(q, xs, U, R, vs);
		for(k=0;k<3;k++) { x[3*i+k] = (REAL)xs[k]; v[3*i+k] = (REAL)vs[k]; }
	}
}
#endif
#endif

double calculate_init_h()
{
	//calculating the initial timesep length
	int i,k;
	errmax = 0;
	REAL ACCELERATION[3];
	#ifdef PERIODIC
	for(i=0;i<N;i++)
	{
		for(k=0;k<3;k++)
		{
			//If we are using periodic boundary conditions, the code move every "out-of-box" particle inside the box
			if(x[3*i+k]<0)
			{
				x[3*i+k] = x[3*i+k] + L;
			}
			if(x[3*i+k]>=L)
			{
				x[3*i+k] = x[3*i+k] - L;
			}
		}
	}
	#elif defined(PERIODIC_Z)
	//Periodic boundary conditions in the z direction
	for(i=0;i<N;i++)
	{
		if(x[3*i+2]<0)
		{
			x[3*i+2] = x[3*i+2] + L;
		}
		if(x[3*i+2]>=L)
		{
			x[3*i+2] = x[3*i+2] - L;
		}
	}
	#elif defined(POINCARE_DODECAHEDRAL)
	// PDS boundary wrapping of the ICs is done in pds_wrap_ic(), which main()
	// calls BEFORE the initial force calculation (so F[] below was computed on
	// already-wrapped positions).
	#endif
	REAL const_beta = 3.0/rho_part/(4.0*pi);
	for(i=0; i<N; i++)
	{
#ifdef PDS_INTRINSIC
		{
			//Under PDS_INTRINSIC the force array holds the RAW 4D tangent, so it must be
			//pushed into the chart before being compared with the chart velocity v[] --
			//mixing the two would mis-scale the initial timestep by ~Omega.
			double q[4]; for(k=0;k<4;k++) q[k] = (double)PDS_Q[4*i+k];
			double t1 = (double)F[3*i], t2 = (double)F[3*i+1], t3 = (double)F[3*i+2];
			double t0 = -(t1*q[1] + t2*q[2] + t3*q[3]) / q[0];
			double s  = 1.0/(1.0 + q[0]);
			double tv[3] = {t1, t2, t3};
			double a3 = pow(a, -3.0);
			for(k=0;k<3;k++)
				ACCELERATION[k] = (REAL)((double)G*(tv[k] - q[k+1]*t0*s)*s*a3
				                         - 2.0*(double)Hubble_param*(double)v[3*i+k]);
		}
#else
		for(k=0;k<3;k++)
		{
			//calculating the maximal acceleration for the initial timestep
			ACCELERATION[k] = (G*F[3*i+k]*(REAL)(pow(a, -3.0)) - 2.0*(REAL)(Hubble_param)*v[3*i+k]);
		}
#endif
                err = sqrt(ACCELERATION[0]*ACCELERATION[0] + ACCELERATION[1]*ACCELERATION[1] + ACCELERATION[2]*ACCELERATION[2])/cbrt(M[i]*const_beta);
		if(err>errmax)
		{
			errmax = err;
		}
	}
	if(COSMOLOGY == 1)
	{
		if (pow(2*ACC_PARAM/errmax, 0.5)*UNIT_T >= 1.0)
			printf("Initial timestep length calculated. h_start=%fGy\n",  (double) pow(2*ACC_PARAM/errmax, 0.5)*UNIT_T);
		else
			printf("Initial timestep length calculated. h_start=%fMy\n",  (double) pow(2*ACC_PARAM/errmax, 0.5)*UNIT_T*1000.0);
	}
	else
	{
		printf("Initial timestep length calculated. h_start=%f\n",  (double) pow(2*ACC_PARAM/errmax, 0.5));
	}
	return (double) pow(2*ACC_PARAM/errmax, 0.5);

}

void step(REAL* x, REAL* v, REAL* F)
{
	//Timing
	double step_omp_start_time = omp_get_wtime();
	//Timing
	int i, j, k;
	#ifdef GLASS_MAKING
	//Variables used for glass making
	REAL dmax,dmean,Force_abs, Fmax, F_mean, A_max, A_mean, A_abs, V_max, V_abs, V_mean;
	dmax = 0.0; //maximal displacement
	dmean = 0.0; //mean displacement
	Force_abs = 0.0; //absolute force
	Fmax = 0.0; //maximal force
	F_mean = 0.0; //mean force
	A_max = 0.0; //maximal acceleration
	A_mean = 0.0; //mean acceleration
	A_abs = 0.0; //absolute acceleration
	V_max = 0.0; //maximal velocity
	V_abs = 0.0; //absolute velocity
	V_mean = 0.0; //mean velocity
	#endif
	#ifdef USE_CUDA
		omp_set_dynamic(0);		// Explicitly disable dynamic teams
		omp_set_num_threads(n_GPU);	// Use n_GPU threads
	#endif
	REAL ACCELERATION[3];
	errmax = 0;
	if(rank == 0)
	{
		printf("KDK Leapfrog integration...\n");
		double t_kdk0 = omp_get_wtime();
		// Per-particle and independent: the only cross-iteration state is the
		// GLASS_MAKING displacement accumulator, so that build stays serial.
		#ifndef GLASS_MAKING
		#pragma omp parallel for schedule(static) num_threads(HOST_OMP_THREADS) \
		                 default(shared) private(i, k, ACCELERATION)
		#endif
		for(i=0; i<N; i++)
		{
#ifdef PDS_INTRINSIC
			//──── Intrinsic S^3 KDK ─────────────────────────────────────────────
			//Kick in the tangent space at q, drift along the exact geodesic.
			//The force arrives as the raw 4D geodesic tangent with its e0 component
			//omitted (see forces.cc); recover it from t.q = 0.
			{
				double R_c = (double)PDS_R_CURV;
				double q[4]; for(k=0;k<4;k++) q[k] = (double)PDS_Q[4*i+k];
				double U[4]; for(k=0;k<4;k++) U[k] = (double)PDS_U[4*i+k];
				double Fs[4];
				Fs[1] = (double)F[3*i]; Fs[2] = (double)F[3*i+1]; Fs[3] = (double)F[3*i+2];
				Fs[0] = -(Fs[1]*q[1] + Fs[2]*q[2] + Fs[3]*q[3]) / q[0];

				//'Kick' (h/2): dU/dt = G*F*a^-3 - 2H*U, entirely within T_q S^3
				double a3 = pow(a, -3.0);
				for(k=0;k<4;k++)
					U[k] += ((double)G*Fs[k]*a3 - 2.0*(double)Hubble_param*U[k])*(h/2.0);
				pds_project_tangent(q, U);

				//'Drift' (h): exact geodesic flow with parallel transport of U
				double q_new[4], U_new[4];
				pds_exp_map(q, U, h, R_c, q_new, U_new);
				for(k=0;k<4;k++) { PDS_Q[4*i+k] = (REAL)q_new[k]; PDS_U[4*i+k] = (REAL)U_new[k]; }

				//keep the derived buffers usable by GLASS_MAKING diagnostics below
				double s = 1.0/(1.0 + q_new[0]);
				double xs[3] = {R_c*q_new[1]*s, R_c*q_new[2]*s, R_c*q_new[3]*s};
				double vs[3]; pds_stereo_vel_from_tangent(q_new, xs, U_new, R_c, vs);
				for(k=0;k<3;k++) { x[3*i+k] = (REAL)xs[k]; v[3*i+k] = (REAL)vs[k]; }
			}
#else
			for(k=0; k<3; k++)
			{
				REAL disp;
				ACCELERATION[k] = (G*F[3*i+k]*(REAL)(pow(a, -3.0)) - 2.0*(REAL)(Hubble_param)*v[3*i+k]);
				//'Kick' operation (h/2)
				disp = ACCELERATION[k]*(REAL)(h/2.0);
				v[3*i+k] += disp;
				//'Drift' operation (h)
				disp = v[3*i+k]*(REAL)(h);
				x[3*i+k] = x[3*i+k] + v[3*i+k]*(REAL)(h);
			}
#endif
			#ifdef GLASS_MAKING
				REAL disp = sqrt(pow(v[3*i]*(REAL)(h), 2) + pow(v[3*i+1]*(REAL)(h), 2) + pow(v[3*i+2]*(REAL)(h), 2));
				dmean +=  disp;
				if(dmax <= disp)
					dmax = disp;
			#endif
			}
		//If we are using periodic boundary conditions, the code move every "out-of-box" particle inside the box
		#ifdef PERIODIC
		for(i=0; i<N; i++)
		{
			for(k=0;k<3;k++)
			{
				if(x[3*i+k]<0)
				{
					x[3*i+k] = x[3*i+k] + L;
				}
				else if(x[3*i+k]>=L)
				{
					x[3*i+k] = x[3*i+k] - L;

				}
			}
		}
		#elif defined(PERIODIC_Z)
		//Periodic boundary conditions in the z direction
		for(i=0; i<N; i++)
		{
			if(x[3*i+2]<0)
			{
				x[3*i+2] = x[3*i+2] + L;
			}
			else if(x[3*i+2]>=L)
			{
				x[3*i+2] = x[3*i+2] - L;
			}
		}
		#elif defined(POINCARE_DODECAHEDRAL)
		// After the drift, wrap any particle that crossed a dodecahedral face back
		// into the fundamental domain.  Also transform the stereographic velocity
		// through the face-identification isometry so it stays coherent with the
		// new position.
		{
#ifdef PDS_INTRINSIC
			//Intrinsic wrap: the state is already (q, U), so the face identification
			//is a pure isometry.  Applying g = q_out (x) conj(q_in) to the tangent
			//replaces the stereographic-Jacobian dance entirely -- and because
			//isometries commute with the exp map, the trajectory is untouched.
			for(i=0; i<N; i++)
			{
				double q_in[4]; for(k=0;k<4;k++) q_in[k] = (double)PDS_Q[4*i+k];
				double q_out[4];
				pds_wrap(q_in, q_out);
				if(!pds_quat_same(q_in, q_out))
				{
					double qic[4]; pds_quat_conj(q_in, qic);
					double gb[4];  pds_quat_mult(q_out, qic, gb);
					double U[4];   for(k=0;k<4;k++) U[k] = (double)PDS_U[4*i+k];
					double Ur[4];  pds_rotate_tangent(gb, U, Ur);
					pds_project_tangent(q_out, Ur);
					for(k=0;k<4;k++) PDS_U[4*i+k] = (REAL)Ur[k];
				}
				for(k=0;k<4;k++) PDS_Q[4*i+k] = (REAL)q_out[k];
			}
			//refresh the derived stereographic buffers for the force/tree/output path
			pds_sync_stereo_for_output();
#else
			double R  = (double)PDS_R_CURV;
			double R2 = R * R;
			// pds_wrap() is a pure function of q_in; every particle is independent.
			#pragma omp parallel for schedule(static) num_threads(HOST_OMP_THREADS) \
			                 default(shared) private(i, k)
			for(i=0; i<N; i++)
			{
				double cx = (double)x[3*i];
				double cy = (double)x[3*i+1];
				double cz = (double)x[3*i+2];
				double r2    = cx*cx + cy*cy + cz*cz;
				double denom = R2 + r2;
				double q_in[4] = { (R2 - r2)/denom,
				                   2.0*R*cx/denom,
				                   2.0*R*cy/denom,
				                   2.0*R*cz/denom };
				double q_out[4];
				pds_wrap(q_in, q_out);
				for(k=0;k<4;k++) PDS_Q[4*i+k] = (REAL)q_out[k];
				double inv_1pq0 = 1.0 / (1.0 + q_out[0]);
				double xo0 = R * q_out[1] * inv_1pq0;
				double xo1 = R * q_out[2] * inv_1pq0;
				double xo2 = R * q_out[3] * inv_1pq0;
				if(!pds_quat_same(q_in, q_out))
				{
					// Face crossing detected: transform velocity to new frame
					double x_in[3]  = {cx,  cy,  cz};
					double x_out[3] = {xo0, xo1, xo2};
					double vel[3]   = {(double)v[3*i], (double)v[3*i+1], (double)v[3*i+2]};
					pds_stereo_vel_transform(q_in, q_out, x_in, x_out, vel, R);
					v[3*i]   = (REAL)vel[0];
					v[3*i+1] = (REAL)vel[1];
					v[3*i+2] = (REAL)vel[2];
				}
				x[3*i]   = (REAL)xo0;
				x[3*i+1] = (REAL)xo1;
				x[3*i+2] = (REAL)xo2;
			}
#endif
		}
		#endif
		printf("KDK kick, drift and boundary wrapping time = %fs\n", omp_get_wtime()-t_kdk0);
	}
	//Bcasting the particle coordinates
#ifdef USE_SINGLE_PRECISION
	MPI_Bcast(x,3*N,MPI_FLOAT,0,MPI_COMM_WORLD);
	#ifdef POINCARE_DODECAHEDRAL
	MPI_Bcast(PDS_Q,4*N,MPI_FLOAT,0,MPI_COMM_WORLD);
	#endif
#else
	MPI_Bcast(x,3*N,MPI_DOUBLE,0,MPI_COMM_WORLD);
	#ifdef POINCARE_DODECAHEDRAL
	MPI_Bcast(PDS_Q,4*N,MPI_DOUBLE,0,MPI_COMM_WORLD);
	#endif
#endif
	//Force calculation
	if(rank == 0)
		printf("Calculating Forces...\n");
	double force_calc_start_time = omp_get_wtime();
	#if defined(PERIODIC)
		forces_periodic(x, F, ID_MPI_min, ID_MPI_max);
	#elif defined(PERIODIC_Z)
		forces_periodic_z(x, F, ID_MPI_min, ID_MPI_max);
	#elif defined(POINCARE_DODECAHEDRAL)
		forces_pds(PDS_Q, F, ID_MPI_min, ID_MPI_max);
	#else
		forces(x, F, ID_MPI_min, ID_MPI_max);
	#endif
	double force_calc_end_time = omp_get_wtime();
	//if the force calculation is finished, the calculated forces should be collected into the rank=0 thread`s F matrix
	if(rank !=0)
	{
		//Sending the calculated forces to the rank=0 thread
#ifdef USE_SINGLE_PRECISION
		MPI_Send(F, 3*N_mpi_thread, MPI_FLOAT, 0, rank, MPI_COMM_WORLD);
#else
		MPI_Send(F, 3*N_mpi_thread, MPI_DOUBLE, 0, rank, MPI_COMM_WORLD);
#endif
	}
	else
	{
		//Receiving the calculated forces from the slave threads and copying them into F
		if(numtasks > 1)
		{
			for(i=1; i<numtasks;i++)
			{
				//the F_buffer should be re-allocated based on the mpi_particle_range[i][2] value.
				if(!(F_buffer = (REAL*)malloc(3*(mpi_particle_range[i][2])*sizeof(REAL))))
				{
					fprintf(stderr, "MPI task %i: failed to allocate memory for F_buffer.\n", rank);
					exit(-2);
				}
				BUFFER_start_ID = mpi_particle_range[i][0];
#ifdef USE_SINGLE_PRECISION
				MPI_Recv(F_buffer, 3*(mpi_particle_range[i][2]), MPI_FLOAT, i, i, MPI_COMM_WORLD, &Stat);
#else
				MPI_Recv(F_buffer, 3*(mpi_particle_range[i][2]), MPI_DOUBLE, i, i, MPI_COMM_WORLD, &Stat);
#endif
				//Copying the received forces into F
				for(j=0; j<mpi_particle_range[i][2]; j++)
				{
					F[3*(BUFFER_start_ID+j)] = F_buffer[3*j];
					F[3*(BUFFER_start_ID+j)+1] = F_buffer[3*j+1];
					F[3*(BUFFER_start_ID+j)+2] = F_buffer[3*j+2];
				}
				free(F_buffer);
			}
		}
	}
	if(rank!=0)
	{
		//sending the time spent in the force calculation to the rank=0 thread (always in double precison)
		double force_calc_time = force_calc_end_time - force_calc_start_time;
		MPI_Send(&force_calc_time, 1, MPI_DOUBLE, 0, rank, MPI_COMM_WORLD);
	}
	else
	{
		double force_calc_time = force_calc_end_time - force_calc_start_time;
		mpi_time_array[0] = force_calc_time;
		//receiving the time spent in the force calculation from the slave threads, and storing it in the mpi_time_array
		if(numtasks > 1)
		{
			for(i=1; i<numtasks;i++)
			{
				MPI_Recv(&force_calc_time, 1, MPI_DOUBLE, i, i, MPI_COMM_WORLD, &Stat);
				mpi_time_array[i] = force_calc_time;
			}
			//Adding the time spent in the force calculation to the mpi_time_array, to calculate the total time spent in the force calculation later
			force_calc_time = 0.0;
			for(i=0; i<numtasks; i++)
			{
					force_calc_time += mpi_time_array[i];
			}
			//Printing the time spent in the force calculation and workload-balance for each MPI thread
			fflush(stdout);
			printf("\nForce calculation time for each MPI thread:\n");
			for(i=0; i<numtasks; i++)
			{
				printf("MPI task %i: %fs, workload balance: %f %%\n", i, mpi_time_array[i], (mpi_time_array[i])/force_calc_time * numtasks * 100.0);
			}
			//Re-calculating the workload of each thread based on the time spent in the force calculation, and re-distributing the particles for the next iteration if the workload balance is too bad (e.g. if one thread takes more than 10% longer than the average time)
			if(numtasks > 1)
			{
				redistribute_workload(mpi_time_array, numtasks, N, mpi_particle_range);
			}
			printf("\n");
		}
	}
	//Bcasting the mpi particle ranges to all threads for the next iteration
	BCAST_MPI_particle_ranges();
	if(rank == 0)
	{
	//Stepping in scale factor and Hubble-parameter
	//if COSMOLOGY == 1, than we step in scalefactor, using the specified cosmological model
	if(COSMOLOGY == 1)
	{
		if(COMOVING_INTEGRATION == 1)
		{
			a = friedmann_solver_step(a, h);
			recalculate_softening();
			a_tmp = a;
			Hubble_param = CALCULATE_Hubble_param(a); //calculating the actual Hubble parameter
			Decel_param = CALCULATE_decel_param(a); //Deceleration parameter
			Omega_m_eff = Omega_m*pow(a, -3)*pow(H0/Hubble_param, 2);
		}
		else
		{
			a_tmp = T;
		}
	}
	else
	{
		//For non-cosmological simulation
		a_tmp = T;
	}
	if(rank == 0)
	{
		REAL const_beta = 3.0/rho_part/(4.0*pi);
		double t_kdk2 = omp_get_wtime();
		// errmax is a global; accumulate into a local so the reduction is well-defined.
		REAL errmax_loc = 0.0;
		#ifndef GLASS_MAKING
		#pragma omp parallel for schedule(static) num_threads(HOST_OMP_THREADS) \
		        default(shared) private(i, k, ACCELERATION) reduction(max: errmax_loc)
		#endif
		for(i=0; i<N; i++)
		{
#ifdef PDS_INTRINSIC
			//Closing 'Kick' (h/2) of the KDK, in the tangent space at q.
			//This MUST act on the canonical state U, not on v[]: under PDS_INTRINSIC
			//v[] is a derived buffer that pds_sync_stereo_for_output() overwrites from
			//U, so kicking v[] here would silently discard half of every step's
			//acceleration (it did -- two-particle convergence came out exactly 2x low).
			{
				double R_c = (double)PDS_R_CURV;
				double q[4]; for(k=0;k<4;k++) q[k] = (double)PDS_Q[4*i+k];
				double U[4]; for(k=0;k<4;k++) U[k] = (double)PDS_U[4*i+k];
				double Fs[4];
				Fs[1] = (double)F[3*i]; Fs[2] = (double)F[3*i+1]; Fs[3] = (double)F[3*i+2];
				Fs[0] = -(Fs[1]*q[1] + Fs[2]*q[2] + Fs[3]*q[3]) / q[0];
				double a3 = pow(a, -3.0);
				double A4[4];
				for(k=0;k<4;k++)
				{
					A4[k] = (double)G*Fs[k]*a3 - 2.0*(double)Hubble_param*U[k];
					U[k] += A4[k]*(h/2.0);
				}
				pds_project_tangent(q, U);
				for(k=0;k<4;k++) PDS_U[4*i+k] = (REAL)U[k];
				//refresh the derived buffers so the diagnostics below see the new state
				double s = 1.0/(1.0 + q[0]);
				double xs[3] = {R_c*q[1]*s, R_c*q[2]*s, R_c*q[3]*s};
				double vs[3]; pds_stereo_vel_from_tangent(q, xs, U, R_c, vs);
				for(k=0;k<3;k++) v[3*i+k] = (REAL)vs[k];
				//error estimator uses the chart-frame acceleration, as in the flat branch
				double Ac[3];
				double t0R = Fs[0]*s;
				for(k=0;k<3;k++)
					Ac[k] = ((double)G*(Fs[k+1] - q[k+1]*t0R)*s*a3
					         - 2.0*(double)Hubble_param*(double)v[3*i+k]);
				for(k=0;k<3;k++) ACCELERATION[k] = (REAL)Ac[k];
			}
#else
			for(k=0; k<3; k++)
			{
				ACCELERATION[k] = (G*F[3*i+k]*(REAL)(pow(a, -3.0)) - 2.0*(REAL)(Hubble_param)*v[3*i+k]);
				//'Kick' operation (h/2)
				v[3*i+k] += ACCELERATION[k]*(REAL)(h/2.0);
			}
#endif
			{
				REAL e = sqrt(ACCELERATION[0]*ACCELERATION[0] + ACCELERATION[1]*ACCELERATION[1] + ACCELERATION[2]*ACCELERATION[2])/cbrt(M[i]*const_beta);
				if(e > errmax_loc) errmax_loc = e;
			}
			#ifdef GLASS_MAKING
			Force_abs = sqrt(pow(F[3*i],2) + pow(F[3*i+1],2) + pow(F[3*i+2],2));
			F_mean += Force_abs; //mean force on a particle
			if(Force_abs > Fmax)
			{
				Fmax = Force_abs; //maximal force between particles (at a=1, without Hubble drag).
			}
			A_abs = sqrt(ACCELERATION[0]*ACCELERATION[0] + ACCELERATION[1]*ACCELERATION[1] + ACCELERATION[2]*ACCELERATION[2]);
			A_mean += A_abs; //mean acceleration on a particle
			if(A_abs > A_max)
			{
				A_max = A_abs; //maximal acceleration what a particle can get. Contains cosmological effects (scaling, Hubble drag, etc.).
			}
			V_abs = sqrt(pow(v[3*i],2) + pow(v[3*i+1],2) + pow(v[3*i+2],2));
			V_mean += V_abs; //mean velocity of a particle
			if(V_abs > V_max)
			{
				V_max = V_abs; //maximal velocity of a particle
			}
			#endif
		}
		/*  Publish the reduction result: `errmax` is the global that
		 *  calculate_h() turns into the next timestep.  Leaving it at 0 silently
		 *  pins h to h_max and disables adaptive timestepping altogether.       */
		errmax = errmax_loc;
		printf("KDK Leapfrog integration...done. Closing kick time = %fs\n", omp_get_wtime()-t_kdk2);
		#ifdef GLASS_MAKING
		dmean /= ((REAL) N);
		V_mean /= ((REAL) N);
		A_mean /= ((REAL) N);
		F_mean /= ((REAL) N);
		const double unit_h = H0_INDEPENDENT_UNITS ? H0*UNIT_V/100.0 : 1.0;
		const char *h_suffix = H0_INDEPENDENT_UNITS ? "/h" : "";
		if(dmax*unit_h>1.0)
			printf("Glass making:\tF_max=%e\tA_max = %e\n\t\tdisp-mean=%fMpc%s\tdisp-maximum = %fMpc%s\n\t\tV_mean = %e\tV_max = %e\n", Fmax, A_max,dmean*unit_h,h_suffix,dmax*unit_h,h_suffix,V_mean,V_max);
		else
			printf("Glass making:\tF_max=%e\tA_max = %e\n\t\tdisp-mean=%fkpc%s\tdisp-maximum = %fkpc%s\n\t\tV_mean = %e\tV_max = %e\n", Fmax, A_max,dmean*unit_h*1000,h_suffix,dmax*unit_h*1000,h_suffix,V_mean,V_max);
		//saving the logfile for glass making
		Log_write_glass(F_mean, Fmax, A_mean, A_max, dmean, dmax, V_mean, V_max);
		#endif
	}
	//Timing
	double step_omp_end_time = omp_get_wtime();
	//Timing
		printf("Timestep wall-clock time = %fs\n", step_omp_end_time-step_omp_start_time);
	}

return;
}
