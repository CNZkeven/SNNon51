#include "snn_infer.h"
#include "snn_weights.h"

static __xdata int16_t s_i1[SNN_HID_SIZE];
static __xdata int16_t s_v1[SNN_HID_SIZE];
static __xdata int16_t s_v2[SNN_OUT_SIZE];
static __xdata uint8_t s_cnt[SNN_OUT_SIZE];

uint8_t snn_predict(const uint8_t *img) {
    uint8_t row;
    uint8_t bit_idx;
    uint8_t idx;
    uint8_t t;
    uint8_t j;
    uint8_t k;
    uint8_t best;
    uint8_t bits;
    uint8_t hid_spikes[4];
    int16_t v;
    const int8_t __code *w_row;

    for (j = 0; j < SNN_HID_SIZE; j++) {
        s_i1[j] = SNN_B1[j];
        s_v1[j] = 0;
    }

    for (k = 0; k < SNN_OUT_SIZE; k++) {
        s_v2[k] = 0;
        s_cnt[k] = 0;
    }

    /* 1. Precompute constant input current (accumulate W1 rows for lit pixels). */
    idx = 0;
    for (row = 0; row < 8; row++) {
        bits = img[row];
        if (bits == 0) {
            idx += 8;
            continue;
        }
        for (bit_idx = 0; bit_idx < 8; bit_idx++) {
            if ((bits & 0x80U) != 0) {
                w_row = SNN_W1[idx];
                for (j = 0; j < SNN_HID_SIZE; j++) {
                    s_i1[j] += (int16_t)w_row[j];
                }
            }
            bits <<= 1;
            idx++;
        }
    }

    /* 2. Time-step simulation (T = 8). */
    for (t = 0; t < SNN_TIME_STEPS; t++) {
        hid_spikes[0] = 0;
        hid_spikes[1] = 0;
        hid_spikes[2] = 0;
        hid_spikes[3] = 0;

        /* Hidden layer LIF update. */
        for (j = 0; j < SNN_HID_SIZE; j++) {
            v = s_v1[j];
            v = (int16_t)(v - (v >> 2) + s_i1[j]);
            if (v < 0) {
                v = 0;
            }
            if (v >= SNN_VTH1) {
                hid_spikes[j >> 3] |= (uint8_t)(1U << (j & 7U));
                v = 0;
            }
            s_v1[j] = v;
        }

        /* Output layer leak and bias. */
        for (k = 0; k < SNN_OUT_SIZE; k++) {
            v = s_v2[k];
            s_v2[k] = (int16_t)(v - (v >> 2) + SNN_B2[k]);
        }

        /* Event-driven W2 accumulation. */
        for (j = 0; j < SNN_HID_SIZE; j++) {
            if ((hid_spikes[j >> 3] & (uint8_t)(1U << (j & 7U))) != 0) {
                w_row = SNN_W2[j];
                for (k = 0; k < SNN_OUT_SIZE; k++) {
                    s_v2[k] += (int16_t)w_row[k];
                }
            }
        }

        /* Output layer spike threshold and negative clamping. */
        for (k = 0; k < SNN_OUT_SIZE; k++) {
            v = s_v2[k];
            if (v < 0) {
                v = 0;
            }
            if (v >= SNN_VTH2) {
                s_cnt[k]++;
                v = 0;
            }
            s_v2[k] = v;
        }
    }

    /* 3. Spike-count decoding with final membrane potential tie-breaking. */
    best = 0;
    for (k = 1; k < SNN_OUT_SIZE; k++) {
        if (s_cnt[k] > s_cnt[best] ||
            (s_cnt[k] == s_cnt[best] && s_v2[k] > s_v2[best])) {
            best = k;
        }
    }

    return best;
}
