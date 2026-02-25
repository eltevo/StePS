#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>
#include "mpi.h"
#include "global_variables.h"
#include "pds_group.h"

int N, rank = 0, numtasks = 1, n_GPU = 1, HOST_OMP_THREADS = 1, N_mpi_thread;
int IS_PERIODIC = 2, COSMOLOGY = 0, COMOVING_INTEGRATION = 0;
REAL PDS_R_CURV = 10, THETA, *x, *M, *SOFT_LENGTH;
REAL M_min = 1, ParticleRadi = 0.1, mass_in_unit_sphere = 0, beta, rho_part;
double H0 = 0, Omega_lambda = 0;
bool ForceError = false, USE_RADIAL_BH_CORRECTION = false;
int RADIAL_BH_FORCE_TABLE_SIZE = 0;
REAL *RADIAL_BH_FORCE_TABLE;

void cpu_forces_pds(REAL *, REAL *, int, int);
void forces_pds(REAL *, REAL *, int, int);

int main()
{
    pds_init();
    N = N_mpi_thread = 4;
    THETA = 1e-6;
    const double angles[] = {0, 0.01, 0.03, 0.15};
    std::vector<REAL> q(4*N), coords(3*N), masses(N, 1), soft(N, 0.1);
    for (int i = 0; i < N; ++i) {
        q[4*i] = cos(angles[i]);
        q[4*i+1] = sin(angles[i]);
        coords[3*i] = PDS_R_CURV*q[4*i+1]/(1+q[4*i]);
    }
    x = coords.data(); M = masses.data(); SOFT_LENGTH = soft.data();
    std::vector<REAL> cpu(3*N, 0), gpu(3*N, 0);
    cpu_forces_pds(q.data(), cpu.data(), 0, N-1);
    forces_pds(q.data(), gpu.data(), 0, N-1);
    for (int i = 0; i < N; ++i) {
        double qi[4], force[4] = {0, 0, 0, 0};
        for (int k = 0; k < 4; ++k) qi[k] = q[4*i+k];
        for (int j = 0; j < N; ++j) {
            double qj[4]; for (int k = 0; k < 4; ++k) qj[k] = q[4*j+k];
            for (int g = 0; g < PDS_N_ISTAR; ++g) {
                if (i == j && fabs(PDS_I_STAR[g][0]) > 1-1e-12) continue;
                double image[4], tangent[4];
                pds_apply_group_element(g, qj, image);
                double chi = pds_chi(qi, image);
                if (chi < 1e-12 || chi > 3.14159265358979-1e-12) continue;
                pds_force_direction(qi, image, tangent);
                double magnitude = masses[j]*pds_green_softened(chi, PDS_R_CURV, soft[i]+soft[j]);
                for (int k = 0; k < 4; ++k) force[k] += magnitude*tangent[k];
            }
        }
        double inv = 1/(1+qi[0]);
        for (int k = 0; k < 3; ++k) {
            double expected = (force[k+1]-qi[k+1]*force[0]*inv)*inv;
            double tolerance = 1e-8*(1+fabs(expected));
            if (!std::isfinite(cpu[3*i+k]) || !std::isfinite(gpu[3*i+k]) ||
                fabs(cpu[3*i+k]-expected) > tolerance || fabs(gpu[3*i+k]-expected) > tolerance) {
                std::fprintf(stderr, "particle %d axis %d expected %.12g CPU %.12g GPU %.12g\n",
                             i, k, expected, (double)cpu[3*i+k], (double)gpu[3*i+k]);
                return 1;
            }
        }
    }
    std::puts("PDS CPU/GPU force comparison passed.");
    return 0;
}
