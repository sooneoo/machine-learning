/** @file hal_linux_x86_64.c
 *  @brief Linux monotonic clock and process memory high-water mark.
 */
#define _POSIX_C_SOURCE 200809L

#include <stdio.h>
#include <string.h>
#include <time.h>

#include "hal/hal.h"


bool hal_clock(double *seconds) {
    struct timespec now;

    if (clock_gettime(CLOCK_MONOTONIC, &now) != 0) {
        return false;
    }

    *seconds = (double)now.tv_sec + (double)now.tv_nsec * 1e-9;
    return true;
}


bool hal_peak_resident(double *mebibytes) {
    char line[256];
    unsigned long kibibytes = 0;
    FILE *status = fopen("/proc/self/status", "r");

    if (status == NULL) {
        return false;
    }

    /* VmHWM describes this executable's address space since exec. */
    while (fgets(line, sizeof(line), status) != NULL) {
        if (strncmp(line, "VmHWM:", 6) == 0) {
            break;
        }
    }

    bool found = !feof(status) && !ferror(status)
            && sscanf(line, "VmHWM: %lu kB", &kibibytes) == 1;
    int closed = fclose(status);

    if (found && closed == 0) {
        *mebibytes = (double)kibibytes / 1024.0;
        return true;
    }

    return false;
}
