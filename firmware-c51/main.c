#include <8052.h>
#include <stdint.h>
#include "display.h"
#include "snn_infer.h"

/* UART frame protocol constants (matching snn-core). */
#define FRAME_HEAD      0xAAU
#define FRAME_TAIL      0x55U
#define CMD_HEAD        0xACU
#define CMD_MODE_MATRIX 0x01U
#define CMD_MODE_SEG    0x02U
#define CMD_MODE_TOGGLE 0x03U

/* Timer 0 Mode 1 ~1ms reload values. */
#ifdef FOSC_110592
#define T0_RELOAD_H 0xFCU
#define T0_RELOAD_L 0x66U
#else
#define T0_RELOAD_H 0xFCU
#define T0_RELOAD_L 0x18U
#endif

/* UART 32-byte RX ring buffer (power of 2) to absorb back-to-back frames during inference. */
#define RX_BUF_SIZE 32U

static volatile uint8_t rx_buf[RX_BUF_SIZE];
static volatile uint8_t rx_head = 0;
static volatile uint8_t rx_tail = 0;
static volatile uint8_t tx_busy = 0;

enum ParseState {
    STATE_WAIT_HEAD = 0,
    STATE_IMG_PAYLOAD,
    STATE_IMG_TAIL,
    STATE_CMD_OP,
    STATE_CMD_TAIL
};

void uart_isr(void) __interrupt(4) {
    uint8_t next;
    if (RI) {
        RI = 0;
        next = (uint8_t)((rx_head + 1U) & (RX_BUF_SIZE - 1U));
        if (next != rx_tail) {
            rx_buf[rx_head] = SBUF;
            rx_head = next;
        }
    }
    if (TI) {
        TI = 0;
        tx_busy = 0;
    }
}

void timer0_isr(void) __interrupt(1) {
    TH0 = T0_RELOAD_H;
    TL0 = T0_RELOAD_L;
    display_tick_1ms();
}

static void uart_init(void) {
    SCON = 0x50; /* Mode 1 (8-bit UART, variable baud), REN = 1 */
    TMOD = (TMOD & 0x0FU) | 0x20U; /* Timer 1 Mode 2 (8-bit auto-reload) */
#ifdef FOSC_110592
    PCON &= (uint8_t)(~0x80U); /* SMOD = 0 -> 9600 bps (12T) / 19200 bps (6T) */
    TH1 = 0xFD;
    TL1 = 0xFD;
#else
    PCON |= 0x80U; /* SMOD = 1 -> 4800 bps @ 12 MHz */
    TH1 = 0xF3;
    TL1 = 0xF3;
#endif
    TR1 = 1;
    ES = 1;
}

static void timer0_init(void) {
    TMOD = (TMOD & 0xF0U) | 0x01U; /* Timer 0 Mode 1 (16-bit) */
    TH0 = T0_RELOAD_H;
    TL0 = T0_RELOAD_L;
    ET0 = 1;
    TR0 = 1;
}

static uint8_t rx_pop(uint8_t *out) {
    if (rx_head == rx_tail) {
        return 0;
    }
    *out = rx_buf[rx_tail];
    rx_tail = (uint8_t)((rx_tail + 1U) & (RX_BUF_SIZE - 1U));
    return 1;
}

static void uart_send_byte(uint8_t c) {
    while (tx_busy) {
    }
    tx_busy = 1;
    SBUF = c;
}

void main(void) {
    uint8_t state = STATE_WAIT_HEAD;
    uint8_t img_buf[8];
    uint8_t img_idx = 0;
    uint8_t cmd_op = 0;
    uint8_t byte;
    uint8_t digit;

    display_init();
    timer0_init();
    uart_init();
    EA = 1;

    while (1) {
        if (!rx_pop(&byte)) {
            continue;
        }

        if (state == STATE_WAIT_HEAD) {
            if (byte == FRAME_HEAD) {
                img_idx = 0;
                state = STATE_IMG_PAYLOAD;
            } else if (byte == CMD_HEAD) {
                state = STATE_CMD_OP;
            }
        } else if (state == STATE_IMG_PAYLOAD) {
            img_buf[img_idx++] = byte;
            if (img_idx >= 8U) {
                state = STATE_IMG_TAIL;
            }
        } else if (state == STATE_IMG_TAIL) {
            if (byte == FRAME_TAIL) {
                digit = snn_predict(img_buf);
                display_set_digit(digit);
                uart_send_byte((uint8_t)('0' + digit));
                state = STATE_WAIT_HEAD;
            } else if (byte == FRAME_HEAD) {
                img_idx = 0;
                state = STATE_IMG_PAYLOAD;
            } else if (byte == CMD_HEAD) {
                state = STATE_CMD_OP;
            } else {
                state = STATE_WAIT_HEAD;
            }
        } else if (state == STATE_CMD_OP) {
            cmd_op = byte;
            state = STATE_CMD_TAIL;
        } else if (state == STATE_CMD_TAIL) {
            if (byte == FRAME_TAIL) {
                if (cmd_op == CMD_MODE_MATRIX) {
                    display_set_mode(MODE_MATRIX);
                    uart_send_byte('M');
                } else if (cmd_op == CMD_MODE_SEG) {
                    display_set_mode(MODE_SEG);
                    uart_send_byte('S');
                } else if (cmd_op == CMD_MODE_TOGGLE) {
                    uart_send_byte((display_toggle_mode() == MODE_MATRIX) ? 'M' : 'S');
                }
                state = STATE_WAIT_HEAD;
            } else if (byte == FRAME_HEAD) {
                img_idx = 0;
                state = STATE_IMG_PAYLOAD;
            } else if (byte == CMD_HEAD) {
                state = STATE_CMD_OP;
            } else {
                state = STATE_WAIT_HEAD;
            }
        } else {
            state = STATE_WAIT_HEAD;
        }
    }
}
