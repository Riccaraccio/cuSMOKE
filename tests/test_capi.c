/* M4.3: the C API (include/cusmoke/cusmoke.h) from plain C99, linked to
 * libcusmoke_c only (docs/capi.md).
 *
 *   test_capi <kinetics-folder>
 *
 * The mechanism must have H2, O2 and N2. Checks:
 *   - errors: a missing mechanism, bad options, bad arguments and a bad cell
 *     return their status and a message, and change nothing;
 *   - species queries;
 *   - cusmoke_mixture_properties against the ideal-gas density computed here;
 *   - four H2/air cells (300, 1000, 1200 and 2000 K, 1 atm) over 1 ms: every
 *     cell succeeds, sum_k Y_k stays 1, the cold cell stays put, the 1200 K
 *     cell ignites, the species sources sum to 0;
 *   - the same four states repeated in a batch of 64 (the buffers grow):
 *     within WARP_UNITS of the batch of four (the warp kernel's J is summed
 *     with atomics, so its rounding depends on scheduling);
 *   - thread-per-state (no atomics), over a shorter dt, in batches of 4 and
 *     8, after cusmoke_reserve, with rho and cp given: bit for bit the batch
 *     of four; and within KERNEL_UNITS of the warp kernel, as 8 lanes per
 *     state is (skipped where the device's shared memory refuses 8 lanes).
 * Exits 0 if every check passes. */
#include "cusmoke/cusmoke.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures = 0;

#define CHECK(cond, ...)                         \
  do {                                           \
    if (!(cond)) {                               \
      ++failures;                                \
      printf("FAIL %s:%d: ", __FILE__, __LINE__); \
      printf(__VA_ARGS__);                       \
      printf("\n");                              \
    }                                            \
  } while (0)

enum { NCELL = 4, NBIG = 64, NTHREAD = 8 };
static const double T0[NCELL] = {300., 1000., 1200., 2000.};
static const double P_ATM = 101325.;
static const double DT = 1e-3;
/* Thread-per-state is slow on large mechanisms (latency per cell; laptop,
 * CRECK 114: 51 s for 4 cells over DT, 24 s over DT_THREAD): its checks run
 * over a shorter dt, and only up to THREAD_NS species. */
static const double DT_THREAD = 1e-5;
static const int THREAD_NS = 64;
static const double R_GAS = 8314.4621; /* J/(kmol K) */
/* Limits in tolerance units (laptop, 2026-11-27, H2/CO and GRI 3.0):
 * WARP_UNITS, the warp kernel against itself in another batch: measured 3.8e-7
 * and 0 (rounding of the atomics), but one flipped accept/reject decision can
 * move a cell by up to its tolerance, so 1. KERNEL_UNITS, two kernels (thread
 * against warp, 8 lanes against 32): measured 0.26 and 1.6, so 20. */
static const double WARP_UNITS = 1.;
static const double KERNEL_UNITS = 20.;

/* Stoichiometric H2/air, mole fractions 2 : 1 : 3.76, as mass fractions. */
static void h2_air(cusmoke_t h, double* y, double T) {
  const int ns = cusmoke_num_species(h);
  const int iH2 = cusmoke_species_index(h, "H2");
  const int iO2 = cusmoke_species_index(h, "O2");
  const int iN2 = cusmoke_species_index(h, "N2");
  const double m_H2 = 2. * cusmoke_molecular_weight(h, iH2);
  const double m_O2 = 1. * cusmoke_molecular_weight(h, iO2);
  const double m_N2 = 3.76 * cusmoke_molecular_weight(h, iN2);
  const double m = m_H2 + m_O2 + m_N2;
  int k;
  for (k = 0; k < ns; ++k)
    y[k] = 0.;
  y[iH2] = m_H2 / m;
  y[iO2] = m_O2 / m;
  y[iN2] = m_N2 / m;
  y[ns] = T;
}

/* Largest difference between two states in units of the default tolerance,
 * |a - b| / (rtol |b| + atol), species clamped to [0, 1] (as
 * tests/batch_dataset.h compares them). */
static double units(const double* a, const double* b, int ns) {
  const cusmoke_options o = cusmoke_default_options();
  double u = 0.;
  int k;
  for (k = 0; k <= ns; ++k) {
    const double x = (k < ns) ? fmin(fmax(a[k], 0.), 1.) : a[k];
    const double z = (k < ns) ? fmin(fmax(b[k], 0.), 1.) : b[k];
    const double w = o.rtol * fabs(z) + ((k < ns) ? o.atol_Y : o.atol_T);
    u = fmax(u, fabs(x - z) / w);
  }
  return u;
}

int main(int argc, char** argv) {
  cusmoke_t h = NULL, other = NULL;
  cusmoke_options opt;
  cusmoke_stats st;
  cusmoke_status s;
  int ns, nv, i, k;
  double u;
  double *y0, *y, *ybig, *src, *keep, P[NBIG], rho[NBIG], cp[NBIG];
  int status[NBIG];

  if (argc != 2) {
    fprintf(stderr, "usage: %s <kinetics-folder>\n", argv[0]);
    return 2;
  }

  /* Errors of cusmoke_init. */
  s = cusmoke_init("/nonexistent/kinetics", NULL, &h);
  CHECK(s == CUSMOKE_ERROR_MECHANISM && h == NULL, "missing mechanism: status %d", (int)s);
  CHECK(strlen(cusmoke_last_error()) > 0, "missing mechanism: no message");
  s = cusmoke_init(NULL, NULL, &h);
  CHECK(s == CUSMOKE_ERROR_INVALID_ARGUMENT, "NULL folder: status %d", (int)s);
  opt = cusmoke_default_options();
  opt.rtol = 0.;
  s = cusmoke_init(argv[1], &opt, &h);
  CHECK(s == CUSMOKE_ERROR_INVALID_ARGUMENT && h == NULL, "rtol 0: status %d", (int)s);
  opt = cusmoke_default_options();
  opt.lanes_per_state = 12;
  s = cusmoke_init(argv[1], &opt, &h);
  CHECK(s == CUSMOKE_ERROR_INVALID_ARGUMENT, "12 lanes: status %d", (int)s);
  opt = cusmoke_default_options();
  opt.radiation_T_env = -300.;
  s = cusmoke_init(argv[1], &opt, &h);
  CHECK(s == CUSMOKE_ERROR_INVALID_ARGUMENT, "radiation_T_env < 0: status %d", (int)s);

  s = cusmoke_init(argv[1], NULL, &h);
  if (s != CUSMOKE_SUCCESS) {
    printf("FAIL cusmoke_init(%s): %s\n", argv[1], cusmoke_last_error());
    return 1;
  }
  ns = cusmoke_num_species(h);
  nv = ns + 1;
  printf("mechanism %s: %d species, %d reactions\n", argv[1], ns, cusmoke_num_reactions(h));

  /* Species. */
  CHECK(ns > 0, "ns = %d", ns);
  k = cusmoke_species_index(h, "H2");
  CHECK(k >= 0 && strcmp(cusmoke_species_name(h, k), "H2") == 0, "H2 at %d", k);
  CHECK(fabs(cusmoke_molecular_weight(h, k) - 2.016) < 0.01, "MW of H2 %g",
        cusmoke_molecular_weight(h, k));
  CHECK(cusmoke_species_index(h, "O2") >= 0 && cusmoke_species_index(h, "N2") >= 0,
        "no O2 or N2");
  CHECK(cusmoke_species_index(h, "NOT_A_SPECIES") == -1, "unknown species found");
  CHECK(cusmoke_species_name(h, -1) == NULL && cusmoke_species_name(h, ns) == NULL,
        "names out of range");
  CHECK(cusmoke_molecular_weight(h, ns) == 0., "MW out of range");
  if (failures) {
    cusmoke_free(h);
    return 1;
  }

  y0 = malloc(sizeof(double) * nv * NBIG);
  y = malloc(sizeof(double) * nv * NBIG);
  ybig = malloc(sizeof(double) * nv * NBIG);
  src = malloc(sizeof(double) * nv * NBIG);
  keep = malloc(sizeof(double) * nv * NBIG);
  for (i = 0; i < NBIG; ++i) {
    h2_air(h, &y0[i * nv], T0[i % NCELL]);
    P[i] = P_ATM;
  }

  /* Mixture properties: rho against P MW / (R T). */
  s = cusmoke_mixture_properties(h, NCELL, y0, P, rho, cp);
  CHECK(s == CUSMOKE_SUCCESS, "mixture_properties: %s", cusmoke_last_error());
  for (i = 0; i < NCELL; ++i) {
    double inv_mw = 0., r;
    for (k = 0; k < ns; ++k)
      inv_mw += y0[i * nv + k] / cusmoke_molecular_weight(h, k);
    r = P[i] / (R_GAS * T0[i] * inv_mw);
    CHECK(fabs(rho[i] - r) <= 1e-12 * r, "cell %d: rho %.17g, expected %.17g", i, rho[i], r);
    CHECK(cp[i] > 1000. && cp[i] < 2500., "cell %d: cp %g J/(kg K)", i, cp[i]);
  }
  printf("H2/air at 300 K, 1 atm: rho %.6f kg/m^3, cp %.2f J/(kg K)\n", rho[0], cp[0]);

  /* Errors of cusmoke_integrate: nothing changes. */
  memcpy(y, y0, sizeof(double) * nv * NCELL);
  s = cusmoke_integrate(h, -1, DT, y, P, NULL, NULL, NULL, NULL, NULL);
  CHECK(s == CUSMOKE_ERROR_INVALID_ARGUMENT, "n = -1: status %d", (int)s);
  s = cusmoke_integrate(h, NCELL, 0., y, P, NULL, NULL, NULL, NULL, NULL);
  CHECK(s == CUSMOKE_ERROR_INVALID_ARGUMENT, "dt = 0: status %d", (int)s);
  s = cusmoke_integrate(h, NCELL, DT, NULL, P, NULL, NULL, NULL, NULL, NULL);
  CHECK(s == CUSMOKE_ERROR_INVALID_ARGUMENT, "y NULL: status %d", (int)s);
  s = cusmoke_integrate(NULL, NCELL, DT, y, P, NULL, NULL, NULL, NULL, NULL);
  CHECK(s == CUSMOKE_ERROR_INVALID_ARGUMENT, "NULL handle: status %d", (int)s);
  y[2 * nv + ns] = -1.;
  s = cusmoke_integrate(h, NCELL, DT, y, P, NULL, NULL, NULL, NULL, &st);
  CHECK(s == CUSMOKE_ERROR_INVALID_ARGUMENT && strstr(cusmoke_last_error(), "cell 2"),
        "T < 0 in cell 2: status %d, \"%s\"", (int)s, cusmoke_last_error());
  y[2 * nv + ns] = T0[2];
  CHECK(memcmp(y, y0, sizeof(double) * nv * NCELL) == 0, "a failed call changed y");
  CHECK(st.n == 0, "a failed call filled stats");
  for (k = 0; k < ns; ++k)
    y[nv + k] = 0.;
  s = cusmoke_integrate(h, NCELL, DT, y, P, rho, cp, NULL, NULL, NULL);
  CHECK(s == CUSMOKE_ERROR_INVALID_ARGUMENT && strstr(cusmoke_last_error(), "cell 1"),
        "no mass in cell 1: status %d, \"%s\"", (int)s, cusmoke_last_error());
  s = cusmoke_integrate(h, 0, DT, NULL, NULL, NULL, NULL, NULL, NULL, &st);
  CHECK(s == CUSMOKE_SUCCESS && st.n == 0, "n = 0: status %d", (int)s);

  /* Four cells, rho and cp from the states. */
  memcpy(y, y0, sizeof(double) * nv * NCELL);
  s = cusmoke_integrate(h, NCELL, DT, y, P, NULL, NULL, src, status, &st);
  CHECK(s == CUSMOKE_SUCCESS, "integrate: %s", cusmoke_last_error());
  printf("4 cells over %g s: %d failed, %lld steps (max %d), %lld rejected, %lld Jacobians; "
         "%.3f s (solve %.3f, transfers %.4f, host %.4f, sources %.4f), %.2f MB on the device\n",
         DT, st.failed, st.steps, st.max_cell_steps, st.rejected, st.jacobians, st.seconds,
         st.seconds_solve, st.seconds_transfer, st.seconds_host, st.seconds_sources,
         st.device_bytes / 1e6);
  CHECK(st.n == NCELL && st.failed == 0 && st.steps > 0 && st.jacobians > 0, "stats");
  CHECK(st.seconds > 0. && st.seconds >= st.seconds_solve && st.device_bytes > 0, "timings");
  for (i = 0; i < NCELL; ++i) {
    double sum = 0., ssum = 0., smax = 0.;
    const double* yi = &y[i * nv];
    CHECK(status[i] == CUSMOKE_CELL_SUCCESS, "cell %d: status %d", i, status[i]);
    for (k = 0; k < ns; ++k) {
      sum += yi[k];
      ssum += src[i * nv + k];
      if (fabs(src[i * nv + k]) > smax)
        smax = fabs(src[i * nv + k]);
    }
    printf("  cell %d: T %7.1f -> %7.1f K, sum Y - 1 = %9.2e, Q %10.3e W/m^3, "
           "sum of species sources %9.2e (max %9.2e) kg/(m^3 s)\n",
           i, T0[i], yi[ns], sum - 1., src[i * nv + ns], ssum, smax);
    CHECK(fabs(sum - 1.) < 1e-10, "cell %d: sum Y - 1 = %g", i, sum - 1.);
    CHECK(fabs(ssum) <= 1e-10 * smax + 1e-300, "cell %d: species sources sum to %g", i, ssum);
    CHECK(isfinite(src[i * nv + ns]), "cell %d: Q not finite", i);
  }
  CHECK(fabs(y[ns] - T0[0]) < 1e-3, "cold cell moved: %g K", y[ns] - T0[0]);
  CHECK(y[2 * nv + ns] > 2000., "1200 K cell did not ignite: %g K", y[2 * nv + ns]);

  /* 64 cells, the same four states repeated: the buffers grow. The default
   * kernel (warp-per-state) scatters J with atomicAdd (WarpStateDevice.cuh),
   * so the order of the additions, hence the rounding of J and of the steps,
   * depends on scheduling: within WARP_UNITS of the tolerance, not bit for bit. */
  memcpy(ybig, y0, sizeof(double) * nv * NBIG);
  s = cusmoke_integrate(h, NBIG, DT, ybig, P, NULL, NULL, NULL, status, &st);
  CHECK(s == CUSMOKE_SUCCESS && st.failed == 0, "64 cells: %s", cusmoke_last_error());
  u = 0.;
  for (i = 0; i < NBIG; ++i)
    u = fmax(u, units(&ybig[i * nv], &y[(i % NCELL) * nv], ns));
  printf("warp-per-state, 64 cells against 4: %.2e tolerance units (limit %.0e), %.3f s\n", u,
         WARP_UNITS, st.seconds);
  CHECK(u <= WARP_UNITS, "64 cells: %g tolerance units off the batch of four", u);

  /* Thread-per-state has no atomics: bit for bit, whatever the batch, after
   * cusmoke_reserve, and with rho and cp given (the values of the NULL path).
   * Over DT_THREAD, against the default kernel over the same dt (in src). */
  memcpy(src, y0, sizeof(double) * nv * NCELL);
  s = cusmoke_integrate(h, NCELL, DT_THREAD, src, P, NULL, NULL, NULL, NULL, &st);
  CHECK(s == CUSMOKE_SUCCESS && st.failed == 0, "4 cells over %g s: %s", DT_THREAD,
        cusmoke_last_error());
  opt = cusmoke_default_options();
  opt.warp_per_state = 0;
  s = CUSMOKE_ERROR_INTERNAL;
  if (ns > THREAD_NS)
    printf("thread-per-state: skipped, %d species > %d\n", ns, THREAD_NS);
  else {
    s = cusmoke_init(argv[1], &opt, &other);
    CHECK(s == CUSMOKE_SUCCESS, "init thread-per-state: %s", cusmoke_last_error());
  }
  if (s == CUSMOKE_SUCCESS) {
    memcpy(keep, y0, sizeof(double) * nv * NCELL);
    s = cusmoke_integrate(other, NCELL, DT_THREAD, keep, P, NULL, NULL, NULL, NULL, &st);
    CHECK(s == CUSMOKE_SUCCESS && st.failed == 0, "thread, 4 cells: %s", cusmoke_last_error());
    u = 0.;
    for (i = 0; i < NCELL; ++i)
      u = fmax(u, units(&keep[i * nv], &src[i * nv], ns));
    printf("thread-per-state against warp-per-state, 4 cells over %g s: %.2e tolerance units "
           "(limit %.0e)\n", DT_THREAD, u, KERNEL_UNITS);
    CHECK(u <= KERNEL_UNITS, "thread against warp: %g tolerance units", u);

    printf("thread-per-state, 4 cells: %.3f s\n", st.seconds);

    memcpy(ybig, y0, sizeof(double) * nv * NTHREAD);
    s = cusmoke_integrate(other, NTHREAD, DT_THREAD, ybig, P, NULL, NULL, NULL, NULL, &st);
    CHECK(s == CUSMOKE_SUCCESS && st.failed == 0, "thread, 8 cells: %s", cusmoke_last_error());
    for (i = 0; i < NTHREAD; ++i)
      CHECK(memcmp(&ybig[i * nv], &keep[(i % NCELL) * nv], sizeof(double) * nv) == 0,
            "thread, 8 cells: cell %d differs from cell %d of the batch of four", i, i % NCELL);

    s = cusmoke_reserve(other, 1000);
    CHECK(s == CUSMOKE_SUCCESS, "reserve: %s", cusmoke_last_error());
    s = cusmoke_mixture_properties(other, NTHREAD, y0, P, rho, cp);
    CHECK(s == CUSMOKE_SUCCESS, "mixture_properties: %s", cusmoke_last_error());
    memcpy(ybig, y0, sizeof(double) * nv * NTHREAD);
    s = cusmoke_integrate(other, NTHREAD, DT_THREAD, ybig, P, rho, cp, NULL, NULL, &st);
    CHECK(s == CUSMOKE_SUCCESS && st.failed == 0, "thread, rho and cp given: %s",
          cusmoke_last_error());
    printf("thread-per-state, 8 cells after reserve(1000): %.3f s, %.2f MB on the device\n",
           st.seconds, st.device_bytes / 1e6);
    for (i = 0; i < NTHREAD; ++i)
      CHECK(memcmp(&ybig[i * nv], &keep[(i % NCELL) * nv], sizeof(double) * nv) == 0,
            "thread, rho and cp given: cell %d differs", i);
    cusmoke_free(other);
  }

  /* 8 lanes per state: the same cells (other lanes, other rounding). */
  opt = cusmoke_default_options();
  opt.lanes_per_state = 8;
  s = cusmoke_init(argv[1], &opt, &other);
  CHECK(s == CUSMOKE_SUCCESS, "init 8 lanes: %s", cusmoke_last_error());
  if (s == CUSMOKE_SUCCESS) {
    memcpy(ybig, y0, sizeof(double) * nv * NCELL);
    s = cusmoke_integrate(other, NCELL, DT, ybig, P, NULL, NULL, NULL, NULL, &st);
    /* The library refuses 8 lanes when a group's shared memory, 4 ns + 1
     * doubles, leaves no block on this device (621 species on 48 KiB): a
     * capacity limit queried at run time, not a failure. Any other error is. */
    if (s == CUSMOKE_ERROR_INVALID_ARGUMENT && strstr(cusmoke_last_error(), "(shared memory)"))
      printf("8 lanes: skipped, %d species do not fit (%s)\n", ns, cusmoke_last_error());
    else {
      CHECK(s == CUSMOKE_SUCCESS && st.failed == 0, "8 lanes: %s", cusmoke_last_error());
      u = 0.;
      for (i = 0; i < NCELL; ++i)
        u = fmax(u, units(&ybig[i * nv], &y[i * nv], ns));
      printf("8 lanes against the default, 4 cells: %.2e tolerance units (limit %.0e)\n", u,
             KERNEL_UNITS);
      CHECK(u <= KERNEL_UNITS, "8 lanes against the default: %g tolerance units", u);
    }
    cusmoke_free(other);
  }

  cusmoke_free(NULL);
  cusmoke_free(h);
  free(y0);
  free(y);
  free(ybig);
  free(src);
  free(keep);
  if (failures) {
    printf("%d check(s) failed\n", failures);
    return 1;
  }
  printf("all checks passed\n");
  return 0;
}
