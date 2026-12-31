#include "vawt_core.h"

#include <stdint.h>
#include <math.h>
#include <string.h>

#define VAWT_PI 3.14159265358979323846

static double vawt_clamp(double value, double lower, double upper)
{
    if (value < lower) {
        return lower;
    }
    if (value > upper) {
        return upper;
    }
    return value;
}

static double vawt_airfoil_lift(double alpha)
{
    const double stall = 0.22;
    const double abs_alpha = fabs(alpha);
    const double linear = 2.0 * VAWT_PI * sin(alpha);
    if (abs_alpha <= stall) {
        return linear;
    }
    {
        const double excess = vawt_clamp(
            (abs_alpha - stall) / (0.5 * VAWT_PI - stall), 0.0, 1.0);
        const double sign = alpha >= 0.0 ? 1.0 : -1.0;
        const double plateau = sign * 1.05;
        const double flat_plate = 1.10 * sin(2.0 * alpha);
        return linear * (1.0 - 0.62 * excess) +
               plateau * 0.35 * excess +
               flat_plate * 0.25 * excess;
    }
}

static double vawt_airfoil_drag(double alpha)
{
    const double abs_alpha = fabs(alpha);
    const double attached = 0.010 + 0.045 * abs_alpha * abs_alpha;
    const double separated = 0.55 + 0.75 * sin(abs_alpha) * sin(abs_alpha);
    const double blend = vawt_clamp((abs_alpha - 0.18) / 0.32, 0.0, 1.0);
    return attached + (separated - attached) * blend;
}

static double vawt_sample_angle(const VawtConfig *cfg,
                                double theta,
                                VawtAzimuthSample *sample)
{
    const double omega = cfg->tip_speed_ratio * cfg->wind_speed /
                         cfg->rotor_radius;
    const double blade_speed = omega * cfg->rotor_radius;
    const double pitch = cfg->pitch_deg * VAWT_PI / 180.0;
    const double platform = cfg->platform_pitch_deg * VAWT_PI / 180.0;
    const double sin_t = sin(theta);
    const double cos_t = cos(theta);
    const double w_tangent = -(cfg->wind_speed * sin_t + blade_speed);
    const double w_normal = cfg->wind_speed * cos_t;
    const double relative = hypot(w_tangent, w_normal);
    const double alpha = atan2(w_normal, -w_tangent) + pitch + platform;
    const double cl = vawt_airfoil_lift(alpha);
    const double cd = vawt_airfoil_drag(alpha);
    /* DMS closure: the local streamtube induces a lower velocity through the
     * rotor than the freestream. This factor is deliberately explicit so the
     * empirical closure can be calibrated later without hiding it in lift. */
    const double dynamic = 0.45 * 0.5 * cfg->rho_air * relative * relative *
                           cfg->chord * cfg->blade_height;
    const double ft = dynamic * (cl * sin(alpha) - cd * cos(alpha));
    const double fn = dynamic * (cl * cos(alpha) + cd * sin(alpha));
    const double tangent_x = -sin_t;
    const double tangent_y = cos_t;
    const double normal_x = cos_t;
    const double normal_y = sin_t;
    if (sample != NULL) {
        sample->azimuth_deg = theta * 180.0 / VAWT_PI;
        sample->relative_velocity = relative;
        sample->angle_of_attack_deg = alpha * 180.0 / VAWT_PI;
        sample->lift_coefficient = cl;
        sample->drag_coefficient = cd;
        sample->tangential_force = ft;
        sample->normal_force = fn;
        sample->torque = ft * cfg->rotor_radius;
        sample->force_x = ft * tangent_x + fn * normal_x;
        sample->force_y = ft * tangent_y + fn * normal_y;
    }
    return ft;
}

int vawt_solve_steady(const VawtConfig *cfg,
                      size_t sample_count,
                      VawtOutputs *out,
                      VawtAzimuthSample *samples)
{
    const int integration_count = 360;
    double sum_torque = 0.0;
    double sum_fx = 0.0;
    double sum_fy = 0.0;
    double sum_fy2 = 0.0;
    double sum_fn = 0.0;
    double support_drag;
    double swept_area;
    double omega;
    double tip_speed;
    double wind_power;
    int i;

    if (cfg == NULL || out == NULL) {
        return 0;
    }
    if (!(cfg->wind_speed >= 0.0) ||
        !(cfg->rotor_radius > 0.0) ||
        !(cfg->blade_height > 0.0) ||
        !(cfg->chord > 0.0) ||
        !(cfg->blade_count >= 2.0) ||
        !(cfg->rho_air > 0.0) ||
        !(cfg->tip_speed_ratio >= 0.0) ||
        sample_count > VAWT_MAX_AZIMUTH_SAMPLES) {
        memset(out, 0, sizeof(*out));
        return 0;
    }

    omega = cfg->tip_speed_ratio * cfg->wind_speed / cfg->rotor_radius;
    tip_speed = omega * cfg->rotor_radius;
    swept_area = 2.0 * cfg->rotor_radius * cfg->blade_height;
    support_drag = 0.5 * cfg->rho_air * cfg->wind_speed * cfg->wind_speed *
                   cfg->support_area * cfg->support_drag_coefficient;

    for (i = 0; i < integration_count; ++i) {
        const double theta = 2.0 * VAWT_PI * (double)i /
                             (double)integration_count;
        int blade;
        for (blade = 0; blade < (int)cfg->blade_count; ++blade) {
            VawtAzimuthSample local;
            const double blade_theta = theta +
                2.0 * VAWT_PI * (double)blade / cfg->blade_count;
            double ft;
            memset(&local, 0, sizeof(local));
            ft = vawt_sample_angle(cfg, blade_theta, &local);
            sum_torque += local.torque;
            sum_fx += local.force_x;
            sum_fy += local.force_y;
            sum_fy2 += local.force_y * local.force_y;
            sum_fn += fabs(local.normal_force);
            (void)ft;
        }
    }

    out->omega_rad_s = omega;
    out->tip_speed_ms = tip_speed;
    out->solidity = cfg->blade_count * cfg->chord /
                    cfg->blade_height;
    out->tip_speed_ratio = cfg->tip_speed_ratio;
    out->torque_nm = sum_torque / (double)integration_count;
    out->power_w = out->torque_nm * omega;
    out->thrust_n = fabs(sum_fx / (double)integration_count) + support_drag;
    out->lateral_force_n = sqrt(sum_fy2 / (double)integration_count);
    out->mean_normal_force_n = sum_fn / (double)integration_count;
    wind_power = 0.5 * cfg->rho_air * swept_area *
                 cfg->wind_speed * cfg->wind_speed * cfg->wind_speed;
    out->cp = wind_power > 0.0 ? out->power_w / wind_power : 0.0;
    out->ct = wind_power > 0.0
                  ? out->thrust_n /
                        (0.5 * cfg->rho_air * swept_area *
                         cfg->wind_speed * cfg->wind_speed)
                  : 0.0;
    out->cq = out->ct * cfg->tip_speed_ratio / 2.0;
    out->parked = cfg->wind_speed < cfg->cut_in ||
                  cfg->wind_speed > cfg->cut_out;
    if (out->parked) {
        out->power_w = 0.0;
        out->torque_nm = 0.0;
        out->cp = 0.0;
        out->cq = 0.0;
    }
    if (cfg->rated_power_w > 0.0 && out->power_w > cfg->rated_power_w) {
        const double ratio = cfg->rated_power_w / out->power_w;
        out->power_w = cfg->rated_power_w;
        out->torque_nm *= ratio;
        out->cp *= ratio;
        out->cq *= ratio;
    }

    if (samples != NULL && sample_count > 0) {
        size_t index;
        for (index = 0; index < sample_count; ++index) {
            const double theta = 2.0 * VAWT_PI * (double)index /
                                 (double)sample_count;
            double torque = 0.0;
            double fx = 0.0;
            double fy = 0.0;
            double fn = 0.0;
            double w = 0.0;
            double alpha = 0.0;
            double cl = 0.0;
            double cd = 0.0;
            int blade;
            for (blade = 0; blade < (int)cfg->blade_count; ++blade) {
                VawtAzimuthSample local;
                const double blade_theta = theta +
                    2.0 * VAWT_PI * (double)blade / cfg->blade_count;
                memset(&local, 0, sizeof(local));
                vawt_sample_angle(cfg, blade_theta, &local);
                torque += local.torque;
                fx += local.force_x;
                fy += local.force_y;
                fn += local.normal_force;
                if (blade == 0) {
                    w = local.relative_velocity;
                    alpha = local.angle_of_attack_deg;
                    cl = local.lift_coefficient;
                    cd = local.drag_coefficient;
                }
            }
            samples[index].azimuth_deg =
                360.0 * (double)index / (double)sample_count;
            samples[index].relative_velocity = w;
            samples[index].angle_of_attack_deg = alpha;
            samples[index].lift_coefficient = cl;
            samples[index].drag_coefficient = cd;
            samples[index].tangential_force =
                out->omega_rad_s > 0.0 ? torque / cfg->rotor_radius : 0.0;
            samples[index].normal_force = fn;
            samples[index].torque = torque;
            samples[index].force_x = fx;
            samples[index].force_y = fy;
        }
    }

    if (!isfinite(out->power_w) || !isfinite(out->thrust_n) ||
        !isfinite(out->lateral_force_n)) {
        memset(out, 0, sizeof(*out));
        return 0;
    }
    return 1;
}

size_t vawt_config_size(void)
{
    return sizeof(VawtConfig);
}

size_t vawt_outputs_size(void)
{
    return sizeof(VawtOutputs);
}

size_t vawt_sample_size(void)
{
    return sizeof(VawtAzimuthSample);
}

static int vawt_grid_valid(const VawtStructuredGrid *grid)
{
    int axis;
    if (grid == NULL || grid->nx == 0 || grid->ny == 0 || grid->nz == 0) {
        return 0;
    }
    for (axis = 0; axis < 3; ++axis) {
        if (!isfinite(grid->minimum[axis]) ||
            !isfinite(grid->maximum[axis]) ||
            !(grid->maximum[axis] > grid->minimum[axis])) {
            return 0;
        }
    }
    if (grid->nx > SIZE_MAX / grid->ny) {
        return 0;
    }
    if (grid->nx * grid->ny > SIZE_MAX / grid->nz) {
        return 0;
    }
    return 1;
}

static size_t vawt_grid_cells(const VawtStructuredGrid *grid)
{
    return grid->nx * grid->ny * grid->nz;
}

static double vawt_cell_center(double minimum,
                               double maximum,
                               size_t count,
                               size_t index)
{
    return minimum + ((double)index + 0.5) *
                     (maximum - minimum) / (double)count;
}

static double vawt_source_coordinate(double coordinate,
                                     double minimum,
                                     double maximum,
                                     size_t count)
{
    double value;
    if (count <= 1) {
        return 0.0;
    }
    value = ((coordinate - minimum) / (maximum - minimum)) *
                (double)count - 0.5;
    return vawt_clamp(value, 0.0, (double)(count - 1));
}

static void vawt_hash_double(uint64_t *hash, double value)
{
    uint64_t bits = 0;
    size_t byte;
    memcpy(&bits, &value, sizeof(bits));
    for (byte = 0; byte < sizeof(bits); ++byte) {
        *hash ^= (bits >> (8 * byte)) & UINT64_C(0xff);
        *hash *= UINT64_C(1099511628211);
    }
}

int vawt_map_structured_fields(const VawtStructuredGrid *source_grid,
                               const double *source_values,
                               const VawtStructuredGrid *target_grid,
                               size_t field_count,
                               double *target_values,
                               VawtFieldMapStats *stats)
{
    size_t source_cells;
    size_t target_cells;
    size_t source_stride_y;
    size_t source_stride_z;
    size_t target_index;
    size_t field;
    uint64_t hash = UINT64_C(1469598103934665603);
    double source_sum = 0.0;
    double target_sum = 0.0;
    double source_minimum = 0.0;
    double source_maximum = 0.0;
    double target_minimum = 0.0;
    double target_maximum = 0.0;
    int have_value = 0;

    if (!vawt_grid_valid(source_grid) || !vawt_grid_valid(target_grid) ||
        source_values == NULL || target_values == NULL ||
        stats == NULL || field_count == 0) {
        return 1;
    }
    source_cells = vawt_grid_cells(source_grid);
    target_cells = vawt_grid_cells(target_grid);
    if (source_cells > SIZE_MAX / field_count ||
        target_cells > SIZE_MAX / field_count) {
        return 1;
    }
    source_stride_y = source_grid->nx;
    source_stride_z = source_grid->nx * source_grid->ny;

    memset(stats, 0, sizeof(*stats));
    for (target_index = 0; target_index < target_cells; ++target_index) {
        const size_t ix = target_index % target_grid->nx;
        const size_t iy = (target_index / target_grid->nx) % target_grid->ny;
        const size_t iz = target_index /
                          (target_grid->nx * target_grid->ny);
        const double x = vawt_cell_center(
            target_grid->minimum[0], target_grid->maximum[0],
            target_grid->nx, ix);
        const double y = vawt_cell_center(
            target_grid->minimum[1], target_grid->maximum[1],
            target_grid->ny, iy);
        const double z = vawt_cell_center(
            target_grid->minimum[2], target_grid->maximum[2],
            target_grid->nz, iz);
        const double sx = vawt_source_coordinate(
            x, source_grid->minimum[0], source_grid->maximum[0],
            source_grid->nx);
        const double sy = vawt_source_coordinate(
            y, source_grid->minimum[1], source_grid->maximum[1],
            source_grid->ny);
        const double sz = vawt_source_coordinate(
            z, source_grid->minimum[2], source_grid->maximum[2],
            source_grid->nz);
        const size_t x0 = (size_t)floor(sx);
        const size_t y0 = (size_t)floor(sy);
        const size_t z0 = (size_t)floor(sz);
        const size_t x1 = x0 + 1 < source_grid->nx ? x0 + 1 : x0;
        const size_t y1 = y0 + 1 < source_grid->ny ? y0 + 1 : y0;
        const size_t z1 = z0 + 1 < source_grid->nz ? z0 + 1 : z0;
        const double fx = sx - (double)x0;
        const double fy = sy - (double)y0;
        const double fz = sz - (double)z0;

        for (field = 0; field < field_count; ++field) {
            double result = 0.0;
            size_t dz;
            for (dz = 0; dz < 2; ++dz) {
                const size_t zz = dz == 0 ? z0 : z1;
                const double wz = dz == 0 ? 1.0 - fz : fz;
                size_t dy;
                for (dy = 0; dy < 2; ++dy) {
                    const size_t yy = dy == 0 ? y0 : y1;
                    const double wy = dy == 0 ? 1.0 - fy : fy;
                    size_t dx;
                    for (dx = 0; dx < 2; ++dx) {
                        const size_t xx = dx == 0 ? x0 : x1;
                        const double wx = dx == 0 ? 1.0 - fx : fx;
                        const size_t source_index =
                            xx + source_stride_y * yy +
                            source_stride_z * zz;
                        result += wx * wy * wz *
                            source_values[source_index * field_count + field];
                    }
                }
            }
            if (!isfinite(result)) {
                return 2;
            }
            target_values[target_index * field_count + field] = result;
            vawt_hash_double(&hash, result);
            target_sum += result;
            if (!have_value) {
                target_minimum = target_maximum = result;
                have_value = 1;
            } else {
                if (result < target_minimum) {
                    target_minimum = result;
                }
                if (result > target_maximum) {
                    target_maximum = result;
                }
            }
        }
    }

    have_value = 0;
    for (target_index = 0; target_index < source_cells; ++target_index) {
        for (field = 0; field < field_count; ++field) {
            const double value =
                source_values[target_index * field_count + field];
            if (!isfinite(value)) {
                return 2;
            }
            source_sum += value;
            if (!have_value) {
                source_minimum = source_maximum = value;
                have_value = 1;
            } else {
                if (value < source_minimum) {
                    source_minimum = value;
                }
                if (value > source_maximum) {
                    source_maximum = value;
                }
            }
        }
    }

    stats->mapped_cells = target_cells;
    stats->field_count = field_count;
    stats->source_minimum = source_minimum;
    stats->source_maximum = source_maximum;
    stats->target_minimum = target_minimum;
    stats->target_maximum = target_maximum;
    stats->source_mean = source_sum /
                         (double)(source_cells * field_count);
    stats->target_mean = target_sum /
                         (double)(target_cells * field_count);
    stats->relative_mean_error = fabs(stats->source_mean) > 1e-30
        ? fabs(stats->target_mean - stats->source_mean) /
          fabs(stats->source_mean)
        : fabs(stats->target_mean - stats->source_mean);
    stats->checksum = hash;
    return 0;
}

int vawt_coupled_advance_stage(int current_stage,
                               int gate_passed,
                               int *next_stage)
{
    if (next_stage == NULL ||
        current_stage < VAWT_COUPLED_STAGE_READY ||
        current_stage >= VAWT_COUPLED_STAGE_COMPLETE ||
        !gate_passed) {
        return 0;
    }
    *next_stage = current_stage + 1;
    return 1;
}

size_t vawt_structured_grid_size(void)
{
    return sizeof(VawtStructuredGrid);
}

size_t vawt_field_map_stats_size(void)
{
    return sizeof(VawtFieldMapStats);
}
