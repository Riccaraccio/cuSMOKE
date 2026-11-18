#pragma once

#include "KineticsDevice.cuh"
#include "Radiation.h"
#include "ThermoView.cuh"

// kP [1/m] at T [K], P [Pa] from Y (y[k], stride 1) and invMWmix = sum_k
// min(Y_k, 1) / MW_k, for a caller that has that sum already: the
// warp-per-state RHS (WarpStateDevice.cuh) takes it from warp_state_setup,
// where the lanes share it, instead of one lane summing all ns species. Y_k is
// bounded by min(Y_k, 1) as in the RHS; on the RHS's own clipped copy (the
// overload below) that leaves every Y_k as it is.
__device__ inline double kPlanckMix(const double T, const double P, const double* y,
                                    const double invMWmix, const Radiation& rv,
                                    const ThermoView& th) {
  const double invT = 1. / T;

  // Calculate mole fractions
  double xr[11];

  for (int s = 0; s < 11; ++s) {
    const int i = rv.index[s];
    if (i >= 0)
      xr[s] = fmin(y[i], 1.0) / (th.MW[i] * invMWmix);
    else
      xr[s] = 0.;
  }

  // Copied from OpenSMOKE
  // 1. Water [1/m/bar]
  double K_H2O = 0.;
  if (T < 2500.)
    K_H2O = -1.3876E+00
            + invT
                  * (5.0731E+03
                     + invT
                           * (-2.4595E+06
                              + invT
                                    * (5.8019E+09
                                       + invT * (-2.3041E+12 + invT * (3.2463E+14)))));  // Nakamura
  else
    K_H2O =
        5.5460E-01
        + invT
              * (-9.7985E+03
                 + invT
                       * (6.4090E+07
                          + invT
                                * (-1.9257E+11
                                   + invT * (3.1871E+14 + invT * (-2.0677E+17)))));  // Frassoldati

  // 2. Carbon dioxide [1/m/bar]
  double K_CO2 = 0.;
  if (T < 860.)
    K_CO2 =
        -3.2951E+02
        + T
              * (4.7368E+00
                 + T
                       * (-2.5009E-02
                          + T
                                * (6.6558E-05
                                   + T
                                         * (-9.4178E-08
                                            + T * (6.7643E-11 + T * (-1.9425E-14))))));  // Nakamura
  else if (T > 2500.)
    K_CO2 = 6.9379E+01
            + T
                  * (-8.5726E-02
                     + T
                           * (4.6526E-05
                              + T
                                    * (-1.3925E-08
                                       + T
                                             * (2.3958E-12
                                                + T
                                                      * (-2.2295E-16
                                                         + T * (8.7228E-21))))));  // Frassoldati
  else
    K_CO2 =
        -8.0566E+00
        + T
              * (2.6921E-01
                 + T
                       * (-5.3035E-04
                          + T
                                * (4.5006E-07
                                   + T
                                         * (-1.9863E-10
                                            + T * (4.4901E-14 + T * (-4.1215E-18))))));  // Nakamura

  // 3. Carbon monoxide [1/m/bar]
  double K_CO = 0.;
  if (T < 865.)
    K_CO =
        3.2799E+01
        + T
              * (-3.7687E-01
                 + T
                       * (1.6586E-03
                          + T
                                * (-3.5452E-06
                                   + T
                                         * (4.0556E-09
                                            + T * (-2.4106E-12 + T * (5.8836E-16))))));  // Nakamura
  else if (T > 2500.)
    K_CO = 3.4400E+00
           + T
                 * (-3.0640E-03
                    + T
                          * (1.0630E-06
                             + T
                                   * (-1.6720E-10
                                      + T
                                            * (9.9570E-15
                                               + T
                                                     * (0.0000E+00
                                                        + T * (0.0000E+00))))));  // Riviere
                                                                                  // (extrapolated
                                                                                  // by Frassoldati)
  else
    K_CO =
        1.1310E+00
        + T
              * (2.2935E-02
                 + T
                       * (-5.1068E-05
                          + T
                                * (4.5899E-08
                                   + T
                                         * (-2.1060E-11
                                            + T * (4.9059E-15 + T * (-4.6155E-19))))));  // Nakamura

  // 4. Methane [1/m/bar]
  double K_CH4 = 0.;
  if (T < 2300.)
    K_CH4 = -1.7121E+00
            + invT
                  * (4.0886E+03
                     + invT
                           * (2.6917E+06
                              + invT
                                    * (-2.9348E+09
                                       + invT
                                             * (9.0450E+11
                                                + invT * (-9.7900E+13)))));  // Riviere (regression
                                                                             // done by Frassoldati)
  else
    K_CH4 = 2.3325E+00
            + invT
                  * (-3.9324E+04
                     + invT
                           * (2.5824E+08
                              + invT
                                    * (-8.0965E+11
                                       + invT
                                             * (1.2509E+15
                                                + invT * (-7.5719E+17)))));  // Riviere (regression
                                                                             // done by Frassoldati)

  // 5. Ammonia [1/m/bar]
  double K_NH3 = 0.;
  if (T < 1100.)
    K_NH3 = 1.1418E+01
            + invT
                  * (-3.5146E+04
                     + invT
                           * (3.2908E+07
                              + invT
                                    * (-6.9947E+09
                                       + invT * (2.2340E+11 + invT * (6.1863E+13)))));  // Nakamura
  else if (T > 2500.)
    K_NH3 = -2.9706E-02
            + invT
                  * (3.3703E+02
                     + invT
                           * (-1.2287E+06
                              + invT
                                    * (1.5001E+09
                                       + invT
                                             * (0.0000E+00
                                                + invT * (0.0000E+00)))));  // Riviere (extrapolated
                                                                            // by Frassoldati)
  else
    K_NH3 = -5.0409E-02
            + invT
                  * (-8.4977E+02
                     + invT
                           * (9.1183E+06
                              + invT
                                    * (-2.9019E+10
                                       + invT * (3.6044E+13 + invT * (-1.2777E+16)))));  // Nakamura

  // 6. NO [1/m/bar]
  double K_NO = 0.;
  if (T < 785.)
    K_NO =
        3.0573E+01
        + T
              * (-3.7121E-01
                 + T
                       * (1.7629E-03
                          + T
                                * (-4.1413E-06
                                   + T
                                         * (5.2412E-09
                                            + T * (-3.4510E-12 + T * (9.3212E-16))))));  // Nakamura
  else if (T > 2500.)
    K_NO = 1.8298E-01
           + T
                 * (-4.7886E-05
                    + T
                          * (5.3689E-09
                             + T
                                   * (0.0000E+00
                                      + T
                                            * (0.0000E+00
                                               + T
                                                     * (0.0000E+00
                                                        + T * (0.0000E+00))))));  // Riviere
                                                                                  // (extrapolated
                                                                                  // by Frassoldati)
  else
    K_NO =
        3.2858E+00
        + T
              * (4.8995E-03
                 + T
                       * (-1.9158E-05
                          + T
                                * (1.9830E-08
                                   + T
                                         * (-9.7583E-12
                                            + T * (2.3738E-15 + T * (-2.3010E-19))))));  // Nakamura

  // 7. N2O [1/m/bar]
  double K_N2O = 0.;
  if (T < 820.)
    K_N2O =
        9.3493E+01
        + T
              * (-1.0433E+00
                 + T
                       * (4.8402E-03
                          + T
                                * (-1.0351E-05
                                   + T
                                         * (1.1505E-08
                                            + T * (-6.5867E-12 + T * (1.5560E-15))))));  // Nakamura
  else if (T > 2500.)
    K_N2O =
        7.7345E-01
        + T
              * (-3.1345E-04
                 + T
                       * (3.5233E-08
                          + T
                                * (0.0000E+00
                                   + T
                                         * (0.0000E+00
                                            + T
                                                  * (0.0000E+00
                                                     + T * (0.0000E+00))))));  // Riviere
                                                                               // (extrapolated by
                                                                               // Frassoldati)
  else
    K_N2O =
        2.6905E+01
        + T
              * (1.2492E-01
                 + T
                       * (-3.7050E-04
                          + T
                                * (3.7380E-07
                                   + T
                                         * (-1.8389E-10
                                            + T * (4.4934E-14 + T * (-4.3785E-18))))));  // Nakamura

  // 8. C2H2 [1/m/bar]
  double K_C2H2 = 0.;
  if (T < 1400.)
    K_C2H2 = 1.0800E-01
             + invT
                   * (1.3200E+03
                      + invT
                            * (1.3600E+06
                               + invT
                                     * (4.1400E+09
                                        + invT * (-8.0800E+11 + invT * (0.0000E+00)))));  // Tuntomo
  else if (T < 3000.)
    K_C2H2 = -8.2100E-01
             + invT
                   * (3.9000E+02
                      + invT
                            * (1.8000E+07
                               + invT
                                     * (-2.6800E+10
                                        + invT
                                              * (1.5800E+13
                                                 + invT * (0.0000E+00)))));  // Tuntomo (modified
                                                                             // by A. Frassoldati)
  else
    K_C2H2 = 5.1100E-01;  // Extrapolated by A. Frassoldati

  // 9. C2H4 [1/m/bar]
  double K_C2H4 = 0.;
  if (T < 1400.)
    K_C2H4 = 7.8700E-01
             + invT
                   * (-2.4900E+03
                      + invT
                            * (9.2600E+06
                               + invT
                                     * (-2.7800E+09
                                        + invT * (2.2700E+11 + invT * (0.0000E+00)))));  // Tuntomo
  else if (T < 3000.)
    K_C2H4 = 1.2300E+00
             + invT
                   * (-1.5200E+04
                      + invT
                            * (6.0500E+07
                               + invT
                                     * (-7.7900E+10
                                        + invT
                                              * (3.7900E+13
                                                 + invT * (0.0000E+00)))));  // Tuntomo (modified
                                                                             // by A. Frassoldati)
  else
    K_C2H4 = 4.6800E-01;

  // 10. C3H6 [1/m/bar]
  double K_C3H6 = 0.;
  if (T < 1400.)
    K_C3H6 =
        3.8800E+01
        + T
              * (-6.4600E-02
                 + T
                       * (4.6700E-05
                          + T
                                * (-1.6300E-08
                                   + T
                                         * (2.2000E-12
                                            + T * (0.0000E+00 + T * (0.0000E+00))))));  // Wakasuki
  else if (T < 3000.)
    K_C3H6 =
        2.2900E+01
        + T
              * (-2.3700E-02
                 + T
                       * (8.6900E-06
                          + T
                                * (-1.1600E-09
                                   + T
                                         * (2.2800E-14
                                            + T
                                                  * (0.0000E+00
                                                     + T * (0.0000E+00))))));  // Wakasuki (modified
                                                                               // by Frassoldati)
  else
    K_C3H6 = 5.3680E-01;  // Extrapolated by A. Frassoldati

  // 11. NC7H16 [1/m/bar]
  double K_NC7H16 = 0.;
  if (T < 1400.)
    K_NC7H16 =
        -1.5179E+01
        + T
              * (6.6905E-02
                 + T
                       * (3.4879E-05
                          + T
                                * (-1.1117E-07
                                   + T
                                         * (4.4372E-11
                                            + T * (0.0000E+00 + T * (0.0000E+00))))));  // Wakasuki
  else if (T < 3000.)
    K_NC7H16 =
        7.7900E+01
        + T
              * (-1.0320E-01
                 + T
                       * (6.0200E-05
                          + T
                                * (-1.6900E-08
                                   + T
                                         * (1.8200E-12
                                            + T
                                                  * (0.0000E+00
                                                     + T * (0.0000E+00))))));  // Wakasuki (modified
                                                                               // by Frassoldati)
  else
    K_NC7H16 = 1.2200E+00;

  // int index[11];        // H2O, CO2, CO, CH4, NH3, NO, N2O, C2H2, C2H4, C3H6, NC7H16; -1 if
  // absent

  const int H2O_index = 0;
  const double as_H2O = (H2O_index >= 0) ? xr[H2O_index] * K_H2O : 0.;
  const int CO2_index = 1;
  const double as_CO2 = (CO2_index >= 0) ? xr[CO2_index] * K_CO2 : 0.;
  const int CO_index = 2;
  const double as_CO = (CO_index >= 0) ? xr[CO_index] * K_CO : 0.;
  const int CH4_index = 3;
  const double as_CH4 = (CH4_index >= 0) ? xr[CH4_index] * K_CH4 : 0.;
  const int NH3_index = 4;
  const double as_NH3 = (NH3_index >= 0) ? xr[NH3_index] * K_NH3 : 0.;
  const int NO_index = 5;
  const double as_NO = (NO_index >= 0) ? xr[NO_index] * K_NO : 0.;
  const int N2O_index = 6;
  const double as_N2O = (N2O_index >= 0) ? xr[N2O_index] * K_N2O : 0.;
  const int C2H2_index = 7;
  const double as_C2H2 = (C2H2_index >= 0) ? xr[C2H2_index] * K_C2H2 : 0.;
  const int C2H4_index = 8;
  const double as_C2H4 = (C2H4_index >= 0) ? xr[C2H4_index] * K_C2H4 : 0.;
  const int C3H6_index = 9;
  const double as_C3H6 = (C3H6_index >= 0) ? xr[C3H6_index] * K_C3H6 : 0.;
  const int NC7H16_index = 10;
  const double as_NC7H16 = (NC7H16_index >= 0) ? xr[NC7H16_index] * K_NC7H16 : 0.;

  const double kPlanck = (as_H2O + as_CO2 + as_CO + as_CH4 + as_NH3 + as_NO + as_N2O + as_C2H2
                          + as_C2H4 + as_C3H6 + as_NC7H16)
                         * (P / 1.e5);  // [1/m]

  return kPlanck;
}

// kP from Y alone (y[k], stride 1, already clipped by min(Y_k, 1)): the sum
// 1/MW_mix over every species, then the overload above. device_batch_reactor_rhs
// calls this one on its clipped copy of Y.
__device__ inline double kPlanckMix(const double T, const double P, const double* y,
                                    const Radiation& rv, const ThermoView& th) {
  return kPlanckMix(T, P, y, inv_mw_mix(y, 1, th, th.ns), rv, th);
}
