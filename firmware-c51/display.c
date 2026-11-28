#include <8052.h>
#include "display.h"

/* 74HC595 pins for 8x8 LED dot matrix rows (J24 shorted to GND) */
#define HC595_SER   P3_4
#define HC595_RCLK  P3_5
#define HC595_SRCLK P3_6

/* 74HC138 digit-select pins for 8-digit 7-segment display */
#define SEG_LSA P2_2
#define SEG_LSB P2_3
#define SEG_LSC P2_4

/* Mode toggle button K3 (active LOW; never touch P3_0 RXD or P3_1 TXD) */
#define KEY_K3 P3_2

#define nop_delay() __asm nop __endasm

static volatile uint8_t s_mode = MODE_MATRIX;
static volatile uint8_t s_digit = DIGIT_STANDBY;
static uint8_t s_scan_idx = 0;
static uint8_t s_k3_cnt = 0;
static uint8_t s_k3_latched = 0;

/*
 * 8x8 LED dot matrix glyphs (8 columns left-to-right, bit 0x01 = top row DPa .. 0x80 = bottom row DPh).
 * Indices 0..9: digits '0'..'9', index 10: standby '-'.
 */
static const uint8_t __code MATRIX_FONT[11][8] = {
    { 0x00, 0x3E, 0x7F, 0x41, 0x41, 0x7F, 0x3E, 0x00 }, /* 0 */
    { 0x00, 0x00, 0x42, 0x7F, 0x7F, 0x40, 0x00, 0x00 }, /* 1 */
    { 0x00, 0x62, 0x73, 0x51, 0x49, 0x4F, 0x46, 0x00 }, /* 2 */
    { 0x00, 0x22, 0x63, 0x49, 0x49, 0x7F, 0x36, 0x00 }, /* 3 */
    { 0x00, 0x18, 0x1C, 0x16, 0x7F, 0x7F, 0x10, 0x00 }, /* 4 */
    { 0x00, 0x2F, 0x6F, 0x49, 0x49, 0x79, 0x31, 0x00 }, /* 5 */
    { 0x00, 0x3E, 0x7F, 0x49, 0x49, 0x7B, 0x32, 0x00 }, /* 6 */
    { 0x00, 0x03, 0x03, 0x71, 0x79, 0x0F, 0x07, 0x00 }, /* 7 */
    { 0x00, 0x36, 0x7F, 0x49, 0x49, 0x7F, 0x36, 0x00 }, /* 8 */
    { 0x00, 0x26, 0x6F, 0x49, 0x49, 0x7F, 0x3E, 0x00 }, /* 9 */
    { 0x00, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x00 }  /* - */
};

/* Active-HIGH 7-segment patterns via 74HC245 on P0. */
static const uint8_t __code SEG_DIGITS[10] = {
    0x3F, 0x06, 0x5B, 0x4F, 0x66, 0x6D, 0x7D, 0x07, 0x7F, 0x6F
};

#define SEG_CHAR_S     0x6DU
#define SEG_CHAR_N     0x54U
#define SEG_CHAR_DASH  0x40U
#define SEG_CHAR_BLANK 0x00U

static void hc595_send(uint8_t dat) {
    uint8_t i;
    /*
     * Row bit mapping: the font uses bit0 = top row (DPa) .. bit7 = bottom row (DPh).
     * On the tested A2 board, 74HC595 Q0 drives the bottom row and Q7 the top row,
     * so shift out LSB first: bit0 enters first and ends up on Q7 (top row).
     * Sending MSB first would vertically flip every glyph.
     */
    for (i = 0; i < 8; i++) {
        HC595_SER = dat & 1U;
        dat >>= 1;
        HC595_SRCLK = 1;
        nop_delay();
        HC595_SRCLK = 0;
    }
    HC595_RCLK = 1;
    nop_delay();
    HC595_RCLK = 0;
}

static void seg_select_pos(uint8_t pos) {
    SEG_LSA = pos & 1U;
    SEG_LSB = (pos >> 1) & 1U;
    SEG_LSC = (pos >> 2) & 1U;
}

void display_init(void) {
    s_mode = MODE_MATRIX;
    s_digit = DIGIT_STANDBY;
    s_scan_idx = 0;
    s_k3_cnt = 0;
    s_k3_latched = 0;

    HC595_SRCLK = 0;
    HC595_RCLK = 0;
    KEY_K3 = 1;
    P0 = 0x00;
    hc595_send(0x00);
}

void display_set_digit(uint8_t d) {
    if (d <= 9U) {
        s_digit = d;
    } else {
        s_digit = DIGIT_STANDBY;
    }
}

void display_set_mode(uint8_t m) {
    uint8_t ea_save = EA;
    EA = 0;
    s_mode = (m == MODE_SEG) ? MODE_SEG : MODE_MATRIX;
    s_scan_idx = 0U;
    EA = ea_save;
}

uint8_t display_get_mode(void) {
    return s_mode;
}

uint8_t display_toggle_mode(void) {
    uint8_t next;
    uint8_t ea_save = EA;
    EA = 0;
    next = (s_mode == MODE_MATRIX) ? MODE_SEG : MODE_MATRIX;
    s_mode = next;
    s_scan_idx = 0U;
    EA = ea_save;
    return next;
}

void display_tick_1ms(void) {
    uint8_t glyph_idx;
    uint8_t row_bits;
    uint8_t seg_pos;
    uint8_t seg_val;

    /* Debounce K3 (P3_2, active LOW, ~20 ms threshold). */
    if (KEY_K3 == 0) {
        if (s_k3_cnt < 20U) {
            s_k3_cnt++;
            if (s_k3_cnt == 20U && s_k3_latched == 0U) {
                s_k3_latched = 1U;
                s_mode = (s_mode == MODE_MATRIX) ? MODE_SEG : MODE_MATRIX;
                s_scan_idx = 0U;
            }
        }
    } else {
        s_k3_cnt = 0;
        s_k3_latched = 0;
    }

    glyph_idx = (s_digit <= 9U) ? s_digit : 10U;

    if (s_mode == MODE_MATRIX) {
        /* Blank before switching columns to minimize ghosting on shared P0. */
        hc595_send(0x00);
        P0 = 0x00;

        row_bits = MATRIX_FONT[glyph_idx][s_scan_idx];
        if (row_bits != 0U) {
            hc595_send(row_bits);
            P0 = (uint8_t)(~(0x80U >> s_scan_idx));
        }
    } else {
        /* Blank P0 first and keep 74HC595 rows off in 7-segment mode. */
        P0 = 0x00;
        if (s_scan_idx == 0U) {
            hc595_send(0x00);
        }

        /* On A2 board 74HC138: pos=7 is leftmost digit, pos=0 is rightmost digit ("Sn-    X"). */
        seg_pos = (uint8_t)(7U - s_scan_idx);
        if (seg_pos == 7U) {
            seg_val = SEG_CHAR_S;
        } else if (seg_pos == 6U) {
            seg_val = SEG_CHAR_N;
        } else if (seg_pos == 5U) {
            seg_val = SEG_CHAR_DASH;
        } else if (seg_pos == 0U) {
            seg_val = (s_digit <= 9U) ? SEG_DIGITS[s_digit] : SEG_CHAR_DASH;
        } else {
            seg_val = SEG_CHAR_BLANK;
        }

        seg_select_pos(seg_pos);
        P0 = seg_val;
    }

    s_scan_idx = (uint8_t)((s_scan_idx + 1U) & 0x07U);
}
