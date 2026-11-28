#ifndef SNN_WEIGHTS_H
#define SNN_WEIGHTS_H

#include <stdint.h>

#ifndef __SDCC
#ifndef __code
#define __code
#endif
#endif

#define SNN_IN_SIZE    64
#define SNN_HID_SIZE   32
#define SNN_OUT_SIZE   10
#define SNN_TIME_STEPS 8
#define SNN_VTH1       1000
#define SNN_VTH2       1000

static const int8_t __code SNN_W1[64][32] = { { 0 } };
static const int16_t __code SNN_B1[32] = { 0 };
static const int8_t __code SNN_W2[32][10] = { { 0 } };
static const int16_t __code SNN_B2[10] = { 0 };

#endif /* SNN_WEIGHTS_H */
