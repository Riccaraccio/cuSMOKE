/* cuSMOKE C API (M4.3): batched stiff chemistry on the GPU for a CFD code.
 *
 * One call integrates n constant-pressure gas reactors (cells) over dt with
 * option C, the per-cell Rosenbrock-W integrator on the GPU (docs/capi.md,
 * docs/integrator-choice.md). The physics is that of the sandbox's gas
 * reactor (reactors.h, gas_batch_nonisothermal_constantpressure):
 *
 *   dY_k/dt = MW_k wdot_k / rho        dT/dt = (Q + divq_rad) / (rho cp)
 *
 * with wdot from the ideal-gas concentrations P/(R T) and rho, cp frozen over
 * dt, or (variable_properties, the sandbox's VARPROP) those of the state at
 * every evaluation. divq_rad is the optically thin radiation of the sandbox
 * (radiation.h, opensmoke_optically_thin: OpenSMOKE++'s kPlanckMix),
 * -4 sigma kP (T^4 - T_env^4), with radiation_T_env > 0; 0 without.
 *
 * Plain C (C99), no CUDA types: a C or C++ program, Basilisk's qcc included,
 * uses it with this header and libcusmoke_c.so only. The library holds its
 * own CUDA runtime and its own copy of OpenSMOKE++, both hidden, so it links
 * next to the OpenSMOKE++ interface Basilisk already uses.
 *
 * Layout. A state is the vector of the sandbox's y0ode: y[k] = Y_k for
 * k < ns, y[ns] = T [K]. A batch puts its cells one after the other:
 * cell i at y[i*(ns+1)], so a batch is n*(ns+1) doubles. Species are in the
 * order of the mechanism's kinetics.xml (cusmoke_species_name).
 *
 * Errors. Every function that can fail returns a cusmoke_status;
 * cusmoke_last_error() gives the message of the last failure on the calling
 * thread. The failure of one cell's integration is not an error of the call:
 * it is reported in that cell's status (cusmoke_cell_status).
 *
 * Threads and devices. A handle is not thread-safe: use one handle per
 * thread (or per MPI rank). Each handle stays on the CUDA device it was
 * created on; the calls restore the thread's current device on return.
 */
#ifndef CUSMOKE_CUSMOKE_H
#define CUSMOKE_CUSMOKE_H

#include <stddef.h>

#if defined(__GNUC__)
#define CUSMOKE_API __attribute__((visibility("default")))
#else
#define CUSMOKE_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Bumped when a declaration below changes. */
#define CUSMOKE_API_VERSION 3

typedef struct cusmoke_s* cusmoke_t; /* opaque handle: one mechanism on one GPU */

typedef enum {
  CUSMOKE_SUCCESS = 0,
  CUSMOKE_ERROR_INVALID_ARGUMENT = 1, /* a NULL pointer, n < 0, dt <= 0, a bad cell or option */
  CUSMOKE_ERROR_MECHANISM = 2,        /* kinetics.xml missing, unreadable or not supported */
  CUSMOKE_ERROR_CUDA = 3,             /* no device, out of device or pinned memory, ... */
  CUSMOKE_ERROR_INTERNAL = 4          /* anything else; the message says what */
} cusmoke_status;

/* Outcome of one cell. The values of RoswBatchStatus (src/RoswBatch.h). A
 * cell that fails keeps the last state its integration accepted, somewhere
 * between t and t + dt: the caller decides what to do with it (the CPU path
 * of the sandbox keeps the state it started from). */
typedef enum {
  CUSMOKE_CELL_SUCCESS = 0,
  CUSMOKE_CELL_SINGULAR_MATRIX = 2, /* every retry of a step hit a zero or non-finite pivot */
  CUSMOKE_CELL_NON_FINITE = 3,      /* NaN or inf in a stage or in the error estimate */
  CUSMOKE_CELL_STEP_TOO_SMALL = 4,  /* the step fell below h_min or below rounding */
  CUSMOKE_CELL_TOO_MANY_STEPS = 5   /* max_steps reached before dt */
} cusmoke_cell_status;

/* Integrator options, fixed at cusmoke_init. Start from
 * cusmoke_default_options() and change what you need. Error test per
 * component: |err_i| <= rtol |y_i| + atol_i, atol_i = atol_Y for every Y_k and
 * atol_T [K] for T. */
typedef struct {
  double rtol;         /* default 1e-7 */
  double atol_Y;       /* default 1e-12 */
  double atol_T;       /* K, default 1e-6 */
  int max_steps;       /* per cell and call, accepted + rejected; default 100000 */
  int jacobian_age;    /* accepted steps one Jacobian may serve; default 20 */
  int warp_per_state;  /* 1 (default): a warp per cell; 0: a thread per cell (ns <= 640) */
  int lanes_per_state; /* warp_per_state: 8, 16, 32, or 0 (default) to choose by the mechanism */
  double h_min;        /* s, smallest step; 0 (default): rounding only */
  double h_max;        /* s, largest step; 0 (default): dt */
  double h0;           /* s, first step; 0 (default): estimated per cell */
  int device;          /* CUDA device ordinal; -1 (default): the current device */
  int variable_properties; /* 1: rho and cp of the state at every RHS evaluation, as the
                            * sandbox with VARPROP (the rho, cp of cusmoke_integrate are
                            * then unused); 0 (default): frozen over dt */
  double radiation_T_env;  /* K; > 0: optically thin radiation to surroundings at this
                            * temperature (the sandbox's TG0); 0 (default): none */
} cusmoke_options;

/* Counters and timings of one cusmoke_integrate call. */
typedef struct {
  int n;                    /* cells integrated */
  int failed;               /* cells whose status is not CUSMOKE_CELL_SUCCESS */
  long long steps;          /* accepted steps, summed over the cells */
  long long rejected;       /* rejected attempts, summed over the cells */
  long long jacobians;      /* Jacobian evaluations, summed over the cells */
  int max_cell_steps;       /* most accepted steps of one cell */
  double seconds;           /* wall clock of the whole call */
  double seconds_host;      /* checking and packing the cells, unpacking the results */
  double seconds_transfer;  /* host-device copies */
  double seconds_solve;     /* the integration on the GPU */
  double seconds_sources;   /* the source terms (0 if not asked for) */
  size_t device_bytes;      /* device memory the handle holds, mechanism tables excluded */
  double seconds_transport; /* cusmoke_transport_properties: its kernels (GPU time) */
  long long transport_shared; /* cusmoke_transport_properties: states in runs that shared
                               * their binary diffusion matrix */
} cusmoke_stats;

CUSMOKE_API cusmoke_options cusmoke_default_options(void);

/* Reads the preprocessed mechanism in kinetics_folder (OpenSMOKE++'s
 * kinetics.xml) and uploads it to the GPU. opt may be NULL (defaults). On
 * success *handle is the new handle; on failure it is NULL. */
CUSMOKE_API cusmoke_status cusmoke_init(const char* kinetics_folder, const cusmoke_options* opt,
                                        cusmoke_t* handle);

/* Frees the handle and its device and pinned memory. NULL is a no-op. */
CUSMOKE_API void cusmoke_free(cusmoke_t handle);

/* Message of the last failed call on this thread ("" if none). Valid until
 * the next failing call on this thread. */
CUSMOKE_API const char* cusmoke_last_error(void);

CUSMOKE_API int cusmoke_num_species(cusmoke_t handle);
CUSMOKE_API int cusmoke_num_reactions(cusmoke_t handle);
/* Name of species k, 0 <= k < ns; NULL if k is out of range. */
CUSMOKE_API const char* cusmoke_species_name(cusmoke_t handle, int k);
/* Index of the species of that name; -1 if the mechanism has none. */
CUSMOKE_API int cusmoke_species_index(cusmoke_t handle, const char* name);
/* Molecular weight of species k [kg/kmol]; 0 if k is out of range. */
CUSMOKE_API double cusmoke_molecular_weight(cusmoke_t handle, int k);

/* Allocates the device and pinned buffers for batches of up to n cells, so
 * that the first cusmoke_integrate of that size does not. Optional: the
 * buffers grow on demand, and never shrink. */
CUSMOKE_API cusmoke_status cusmoke_reserve(cusmoke_t handle, int n);

/* Density [kg/m^3] and heat capacity [J/(kg K)] of n cells, ideal gas and
 * NASA-7, from y (the batch layout above) and P [Pa, n]. Y is clipped at 0 and
 * normalized first, as cuSMOKE's reference datasets do. rho and cp: [n] out.
 * These are what cusmoke_integrate uses when its rho or cp is NULL. */
CUSMOKE_API cusmoke_status cusmoke_mixture_properties(cusmoke_t handle, int n, const double* y,
                                                      const double* P, double* rho, double* cp);

/* Integrates n cells over dt [s].
 *   y        [n*(ns+1)] in: the states at t; out: the states at t + dt
 *   P        [n] Pa, constant over dt
 *   rho, cp  [n] kg/m^3 and J/(kg K), frozen over dt. Either may be NULL:
 *            then each cell's own value at t (cusmoke_mixture_properties)
 *   sources  [n*(ns+1)] out, or NULL: at the states at t + dt, MW_k wdot_k
 *            [kg/(m^3 s)] for k < ns and the heat release Q [W/m^3] in slot
 *            ns, plus divq_rad with radiation, i.e. rho dY_k/dt and
 *            rho cp dT/dt (the sandbox's `sources`)
 *   status   [n] out, or NULL: cusmoke_cell_status of each cell
 *   stats    out, or NULL
 * Every cell must have a finite T > 0, a finite P > 0, finite Y_k with
 * sum_k max(Y_k, 0)/MW_k > 0, and, if given, finite rho > 0 and cp > 0;
 * otherwise the call returns CUSMOKE_ERROR_INVALID_ARGUMENT, names the first
 * bad cell, and changes nothing. n = 0 is a valid empty call. */
CUSMOKE_API cusmoke_status cusmoke_integrate(cusmoke_t handle, int n, double dt, double* y,
                                             const double* P, const double* rho, const double* cp,
                                             double* sources, int* status, cusmoke_stats* stats);

/* Source terms of n states, without integrating (Phase 2: the chemistry of
 * the premixed flame, docs/premixed-flame.md).
 *   y        [n*(ns+1)] the states (the batch layout above)
 *   P        [n] Pa
 *   sources  [n*(ns+1)] out: MW_k wdot_k [kg/(m^3 s)] for k < ns and the heat
 *            release Q [W/m^3] in slot ns, plus divq_rad with radiation:
 *            those of cusmoke_integrate, at the states given
 *   stats    out, or NULL: n and the timings: seconds (the call), seconds_host
 *            (checks and staging), and the GPU's own times (CUDA events) of the
 *            copies (seconds_transfer) and of the kernel (seconds_sources); the
 *            rest of seconds is launch and synchronization latency
 * The rates are those of the reactor's RHS: concentrations P/(R T) X_k, with X
 * from Y as given (not clipped at 0 nor normalized: a flame's Newton
 * iterates are rates at those exact values), except Y_k > 1 taken as 1 and T
 * clamped to [200, 5000] K. Warp or thread per state as the options say.
 * Every state must have a finite T > 0, a finite P > 0, finite Y_k and
 * sum_k min(Y_k, 1)/MW_k > 0; otherwise CUSMOKE_ERROR_INVALID_ARGUMENT, naming
 * the first bad state, and sources unchanged. */
CUSMOKE_API cusmoke_status cusmoke_source_terms(cusmoke_t handle, int n, const double* y,
                                                const double* P, double* sources,
                                                cusmoke_stats* stats);

/* Transport properties of n states (Phase 2: the transport of the premixed
 * flame, docs/flame-transport.md), as OpenSMOKE++'s
 * TransportPropertiesMap_CHEMKIN gives them from the same kinetics.xml, with
 * X the mole fractions from Y as given (not clipped nor normalized):
 *   y        [n*(ns+1)] the states (the batch layout above)
 *   P        [n] Pa
 *   lambda   [n] out: mixture thermal conductivity [W/(m K)]
 *            (ThermalConductivity)
 *   gamma    [n*ns] out: mixture-averaged diffusion coefficients [m^2/s]
 *            (MassDiffusionCoefficients, no species bundling)
 *   theta    [n*nl] out, or NULL: thermal diffusion ratios of the nl light
 *            species (ThermalDiffusionRatios; entry l of a state is that of
 *            species cusmoke_transport_light_species(handle, l))
 *   stats    out, or NULL: n, seconds, seconds_host, seconds_transfer
 *            (copies, GPU time) and seconds_transport (kernels, GPU time)
 * Consecutive states with bitwise equal T and P share their binary diffusion
 * coefficients (one matrix per run, as a flame Jacobian's columns at one
 * point); a state's results are the same bits whatever its neighbours.
 * Every state must have a finite T > 0, a finite P > 0, finite Y_k and
 * sum_k Y_k/MW_k > 0; otherwise CUSMOKE_ERROR_INVALID_ARGUMENT, naming the
 * first bad state. CUSMOKE_ERROR_MECHANISM if kinetics.xml has no transport
 * data this function reads (CHEMKIN, version 07-12-2023). */
CUSMOKE_API cusmoke_status cusmoke_transport_properties(cusmoke_t handle, int n, const double* y,
                                                        const double* P, double* lambda,
                                                        double* gamma, double* theta,
                                                        cusmoke_stats* stats);

/* Number of light species (MW <= 5 kg/kmol), which have thermal diffusion
 * ratios; -1 if the mechanism has no transport data. */
CUSMOKE_API int cusmoke_transport_num_light(cusmoke_t handle);
/* Species index of light species l, 0 <= l < nl; -1 if out of range. */
CUSMOKE_API int cusmoke_transport_light_species(cusmoke_t handle, int l);

#ifdef __cplusplus
}
#endif

#endif /* CUSMOKE_CUSMOKE_H */
