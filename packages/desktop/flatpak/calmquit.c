/*
 * Lets Greenlight close normally when the D-Bus connection goes away first.
 *
 * When Steam ends the app (or the session stops), everything inside the Flatpak is stopped at once, and the
 * D-Bus proxy is often gone before the app has finished closing. Chromium treats a lost connection as a fatal
 * error and aborts (dbus/bus.cc, Bus::OnConnectionDisconnected), which leaves a crash report of 20 - 270 MB.
 *
 * This library is preloaded (ZYPAK_LD_PRELOAD in run.sh) and hides that one message from Chromium. The app goes on
 * with its normal exit; if it is still there after a few seconds, the process is ended without a crash report.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stdatomic.h>
#include <string.h>
#include <unistd.h>

#define SECONDS_TO_CLOSE 3

typedef unsigned int (*is_signal_fn)(void *message, const char *iface, const char *member);

static atomic_flag closing = ATOMIC_FLAG_INIT;

static void *end_later(void *unused)
{
    (void)unused;
    sleep(SECONDS_TO_CLOSE);
    _exit(0);
    return NULL;
}

unsigned int dbus_message_is_signal(void *message, const char *iface, const char *member)
{
    static _Atomic(is_signal_fn) known;
    is_signal_fn real = atomic_load(&known);

    if (real == NULL) {
        real = (is_signal_fn)dlsym(RTLD_NEXT, "dbus_message_is_signal");
        if (real == NULL) {
            return 0;
        }
        atomic_store(&known, real);
    }

    unsigned int result = real(message, iface, member);

    if (result != 0 && iface != NULL && member != NULL
        && strcmp(iface, "org.freedesktop.DBus.Local") == 0 && strcmp(member, "Disconnected") == 0) {
        if (!atomic_flag_test_and_set(&closing)) {
            pthread_t thread;
            if (pthread_create(&thread, NULL, end_later, NULL) != 0) {
                _exit(0);
            }
            pthread_detach(thread);
        }
        return 0;
    }

    return result;
}
