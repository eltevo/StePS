#include "../../src/forces_cuda.cu"
#include <cmath>
#include <cstdio>
#include <vector>

#define CUDA_CHECK(call) do { \
    cudaError_t status = (call); \
    if (status != cudaSuccess) { \
        fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(status)); \
        return 1; \
    } \
} while (0)

__global__ void check_softening(double *out, const double *chis, int n, double R, double beta)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        double chi = chis[i];
        out[2*i] = pds_green_soft_dev(chi, R, beta);
        out[2*i+1] = pds_green_soft_cd_dev(chi, cos(chi), R, beta);
    }
}

static double expected_force(double chi, double R, double beta)
{
    const double pi_value = 3.14159265358979;
    if (chi < 1e-12 || chi > pi_value-1e-12) return 0;
    const double A = R*sin(chi);
    const double comp = 1-(2*chi-sin(2*chi))/(2*pi_value);
    if (chi >= pi_value/2 || A >= beta) return comp/(A*A);
    const double u = A/beta;
#ifdef GRAVITYSOFTENINGC2
    const double factor = 14 - 84*u*u + 140*u*u*u - 90*u*u*u*u + 21*u*u*u*u*u;
#else
    const double factor = u <= 0.5
        ? 32*u*u*u - 38.4*u*u + 32.0/3
        : -32*u*u*u/3 + 38.4*u*u - 48*u + 64.0/3 - 1/(15*u*u*u);
#endif
    return comp*A*factor/(beta*beta*beta);
}

int main()
{
    const double R = 10, beta = 1;
    const double chis[] = {0, 1e-13, asin(1e-5/R), asin(0.5/R),
        asin(0.999999/R), asin(1.0/R), asin(1.000001/R), 1.7,
        3.14159265358979-1e-13};
    const int n = sizeof(chis)/sizeof(chis[0]);
    double *dchis, *dvalues, values[2*n];
    CUDA_CHECK(cudaMalloc(&dchis, sizeof(chis)));
    CUDA_CHECK(cudaMalloc(&dvalues, sizeof(values)));
    CUDA_CHECK(cudaMemcpy(dchis, chis, sizeof(chis), cudaMemcpyHostToDevice));
    check_softening<<<1, 32>>>(dvalues, dchis, n, R, beta);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(values, dvalues, sizeof(values), cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; ++i) {
        double expected = expected_force(chis[i], R, beta);
        double host = pds_green_softened(chis[i], R, beta);
        double tolerance = 1e-10 * (1 + fabs(expected));
        if (fabs(host-expected) > tolerance || fabs(values[2*i]-expected) > tolerance ||
            fabs(values[2*i+1]-expected) > tolerance) {
            fprintf(stderr, "softening chi=%.17g expected=%.17g host=%.17g GPU=%.17g BH=%.17g\n",
                    chis[i], expected, host, values[2*i], values[2*i+1]);
            return 1;
        }
    }
    CUDA_CHECK(cudaFree(dchis));
    CUDA_CHECK(cudaFree(dvalues));

    pds_init();
    CUDA_CHECK(cudaMemcpyToSymbol(PDS_I_STAR_DEV, PDS_I_STAR, sizeof(PDS_I_STAR)));
    const int first = 5, count = 1101, size = first+count;
    std::vector<REAL> q(4*size), mass(size, 1), soft(size, 0.5);
    for (int i = 0; i < size; ++i) {
        double angle = i == 0 ? 0 : 0.035 + (i % 5)*0.001;
        q[4*i] = cos(angle);
        q[4*i+1] = sin(angle);
    }
    REAL *dq, *dm, *ds, *out;
    PDSNodeDev *dtree;
    CUDA_CHECK(cudaMalloc(&dq, q.size()*sizeof(REAL)));
    CUDA_CHECK(cudaMalloc(&dm, mass.size()*sizeof(REAL)));
    CUDA_CHECK(cudaMalloc(&ds, soft.size()*sizeof(REAL)));
    CUDA_CHECK(cudaMalloc(&out, 3*count*sizeof(REAL)));
    CUDA_CHECK(cudaMalloc(&dtree, sizeof(PDSNodeDev)));
    CUDA_CHECK(cudaMemcpy(dq, q.data(), q.size()*sizeof(REAL), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dm, mass.data(), mass.size()*sizeof(REAL), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ds, soft.data(), soft.size()*sizeof(REAL), cudaMemcpyHostToDevice));
    PDSNodeDev node = {};
    node.qc[0] = 1; node.mass = 1; node.soft = 0.5; node.escape = 1; node.is_leaf = 1;
    CUDA_CHECK(cudaMemcpy(dtree, &node, sizeof(node), cudaMemcpyHostToDevice));
    std::vector<REAL> expected(3*count), actual(3*count);
    for (int bh = 0; bh < 2; ++bh) {
        for (int pass = 0; pass < 2; ++pass) {
            CUDA_CHECK(cudaMemset(out, 0, 3*count*sizeof(REAL)));
            int blocks = pass ? 1 : (count + BLOCKSIZE-1)/BLOCKSIZE;
            if (bh)
                ForceKernel_pds_bh<<<blocks, BLOCKSIZE>>>(count, dq, out, ds, dtree,
                    1, R, 0.09, first, first+count-1, NULL);
            else
                ForceKernel_pds<<<blocks, BLOCKSIZE>>>(count, 1, dq, out, 2, dm, ds,
                    R, first, first+count-1);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy(actual.data(), out, 3*count*sizeof(REAL), cudaMemcpyDeviceToHost));
            if (!pass) expected = actual;
            else for (int i = 0; i < 3*count; ++i) {
                if (!std::isfinite(actual[i]) || actual[i] != expected[i] ||
                    (i % 3 == 0 && actual[i] == 0)) {
                    fprintf(stderr, "grid bh=%d index=%d expected=%g got=%g\n",
                            bh, i, (double)expected[i], (double)actual[i]);
                    return 1;
                }
            }
        }
        if (expected[0] == 0) {
            fprintf(stderr, "grid bh=%d did not exercise a force\n", bh);
            return 1;
        }
    }
    CUDA_CHECK(cudaFree(dq)); CUDA_CHECK(cudaFree(dm)); CUDA_CHECK(cudaFree(ds));
    CUDA_CHECK(cudaFree(out)); CUDA_CHECK(cudaFree(dtree));
    puts("PDS softening and CUDA grid-stride tests passed.");
    return 0;
}
