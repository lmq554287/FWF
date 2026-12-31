#ifndef VAWT_CORE_H
#define VAWT_CORE_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define VAWT_MAX_AZIMUTH_SAMPLES 360
#define VAWT_COUPLED_STAGE_READY 0
#define VAWT_COUPLED_STAGE_ALM 1
#define VAWT_COUPLED_STAGE_MAPPING 2
#define VAWT_COUPLED_STAGE_RANS 3
#define VAWT_COUPLED_STAGE_COMPLETE 4

typedef struct {
    double wind_speed;
    double rotor_radius;
    double blade_height;
    double chord;
    double blade_count;
    double rho_air;
    double pitch_deg;
    double tip_speed_ratio;
    double support_drag_coefficient;
    double support_area;
    double platform_pitch_deg;
    double platform_pitch_amplitude_deg;
    double wave_period;
    double rated_power_w;
    double cut_in;
    double cut_out;
} VawtConfig;

typedef struct {
    double azimuth_deg;
    double relative_velocity;
    double angle_of_attack_deg;
    double lift_coefficient;
    double drag_coefficient;
    double tangential_force;
    double normal_force;
    double torque;
    double force_x;
    double force_y;
} VawtAzimuthSample;

typedef struct {
    double power_w;
    double torque_nm;
    double cp;
    double ct;
    double cq;
    double thrust_n;
    double lateral_force_n;
    double mean_normal_force_n;
    double omega_rad_s;
    double tip_speed_ms;
    double solidity;
    double tip_speed_ratio;
    int parked;
} VawtOutputs;

/* Cell-centred structured grid used by the native coarse-to-fine transfer.
 * OpenFOAM blockMesh ordering is x-fastest, then y, then z. */
typedef struct {
    double minimum[3];
    double maximum[3];
    size_t nx;
    size_t ny;
    size_t nz;
} VawtStructuredGrid;

typedef struct {
    size_t mapped_cells;
    size_t field_count;
    double source_minimum;
    double source_maximum;
    double target_minimum;
    double target_maximum;
    double source_mean;
    double target_mean;
    double relative_mean_error;
    uint64_t checksum;
} VawtFieldMapStats;

int vawt_solve_steady(const VawtConfig *config,
                      size_t sample_count,
                      VawtOutputs *outputs,
                      VawtAzimuthSample *samples);

size_t vawt_config_size(void);
size_t vawt_outputs_size(void);
size_t vawt_sample_size(void);

/* Trilinear cell-centre transfer. Values are interleaved cell-major:
 * value[(cell * field_count) + field]. Caller owns both arrays. */
int vawt_map_structured_fields(const VawtStructuredGrid *source_grid,
                               const double *source_values,
                               const VawtStructuredGrid *target_grid,
                               size_t field_count,
                               double *target_values,
                               VawtFieldMapStats *stats);

/* Native stage gate: a stage can only advance by one step when its external
 * mesh/mapping/execution gate has passed. */
int vawt_coupled_advance_stage(int current_stage,
                               int gate_passed,
                               int *next_stage);

size_t vawt_structured_grid_size(void);
size_t vawt_field_map_stats_size(void);

#ifdef __cplusplus
}
#endif

#endif
