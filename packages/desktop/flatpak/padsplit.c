/*
 * Lets Greenlight see every gamepad when several of them are "virtual" devices.
 *
 * Chromium tells gamepads apart by the part of their path before the word "input" (device/gamepad/
 * udev_gamepad_linux.cc). The gamepads that Steam makes are all in /sys/devices/virtual/input, and so is an Xbox
 * controller on a cable with the xbox-gip driver of newer SteamOS versions. Chromium takes them all for one gamepad,
 * reads only the one it found last, and the others are dead. (Over Bluetooth a controller has a path of its own.)
 *
 * This library is preloaded (ZYPAK_LD_PRELOAD in run.sh) and gives each of these devices a path of its own:
 *   /sys/devices/virtual/input/input41  ->  /sys/devices/virtual/pad41/input/input41
 * Chromium only compares this text, it does not open it.
 */
#define _GNU_SOURCE
#include <ctype.h>
#include <dlfcn.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define VIRTUAL_INPUT "/sys/devices/virtual/input/input"

typedef const char *(*get_syspath_fn)(void *device);

struct path {
    struct path *next;
    char text[96];
};

/* The number at the end of the path of a virtual input device itself (not of its js / event nodes), else NULL */
static const char *virtual_number(const char *path)
{
    if (path == NULL || strncmp(path, VIRTUAL_INPUT, strlen(VIRTUAL_INPUT)) != 0) {
        return NULL;
    }

    const char *number = path + strlen(VIRTUAL_INPUT);
    size_t length = strlen(number);
    if (length == 0 || length > 10) {
        return NULL;
    }
    for (size_t i = 0; i < length; i++) {
        if (!isdigit((unsigned char)number[i])) {
            return NULL;
        }
    }
    return number;
}

/* The caller keeps the pointer for as long as it has the device, so each text is made once and stays */
static const char *own_path(const char *path, const char *number)
{
    static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
    static struct path *paths = NULL;
    char text[sizeof(((struct path *)0)->text)];
    struct path *entry;

    snprintf(text, sizeof(text), "/sys/devices/virtual/pad%s/input/input%s", number, number);

    pthread_mutex_lock(&lock);
    for (entry = paths; entry != NULL; entry = entry->next) {
        if (strcmp(entry->text, text) == 0) {
            break;
        }
    }
    if (entry == NULL) {
        entry = malloc(sizeof(*entry));
        if (entry != NULL) {
            memcpy(entry->text, text, sizeof(text));
            entry->next = paths;
            paths = entry;
        }
    }
    pthread_mutex_unlock(&lock);

    return entry != NULL ? entry->text : path;
}

const char *udev_device_get_syspath(void *device)
{
    static _Atomic(get_syspath_fn) known;
    get_syspath_fn real = atomic_load(&known);

    if (real == NULL) {
        real = (get_syspath_fn)dlsym(RTLD_NEXT, "udev_device_get_syspath");
        if (real == NULL) {
            return NULL;
        }
        atomic_store(&known, real);
    }

    const char *path = real(device);
    const char *number = virtual_number(path);

    return number != NULL ? own_path(path, number) : path;
}
