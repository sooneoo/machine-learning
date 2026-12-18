/** @file hal.h
 *  @brief Platform services used by the experiment runner.
 */
#ifndef NN_HAL_H
#define NN_HAL_H

#include <stdbool.h>

/** @brief Read monotonic elapsed-clock seconds. @return Success status. */
bool hal_clock(double *seconds);

/** @brief Read this process's peak resident memory in MiB.
 *  @param mebibytes Writable destination.
 *  @return Success status.
 */
bool hal_peak_resident(double *mebibytes);

#endif
