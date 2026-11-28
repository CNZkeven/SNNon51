#ifndef SNN_INFER_H
#define SNN_INFER_H

#include <stdint.h>

#ifndef __SDCC
#ifndef __code
#define __code
#endif
#ifndef __xdata
#define __xdata
#endif
#endif

uint8_t snn_predict(const uint8_t *img);

#endif /* SNN_INFER_H */
