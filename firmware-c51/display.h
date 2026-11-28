#ifndef DISPLAY_H
#define DISPLAY_H

#include <stdint.h>

#define MODE_MATRIX   0U
#define MODE_SEG      1U
#define DIGIT_STANDBY 0xFFU

void display_init(void);
void display_set_digit(uint8_t d);
void display_set_mode(uint8_t m);
uint8_t display_get_mode(void);
uint8_t display_toggle_mode(void);
void display_tick_1ms(void);

#endif /* DISPLAY_H */
