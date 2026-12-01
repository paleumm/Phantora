// The simulated host of this process. Several simulated hosts can share one container (cluster-sim's
// worker mode): each launcher sets PHANTORA_HOSTNAME=host-<k>, and every gethostname() in the rank
// processes (this stub is preloaded into them) returns it: the CUDA/NCCL stub, PyTorch's function tracer
// (torch/csrc/profiler/standalone/function_tracer.cpp) and Python's socket.gethostname(). Without the
// variable, the machine's host name, as before.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

int gethostname(char *name, size_t len) {
    const char *h = getenv("PHANTORA_HOSTNAME");
    if (h && *h) {
        size_t n = strlen(h);
        if (n + 1 > len) {
            errno = ENAMETOOLONG;
            return -1;
        }
        memcpy(name, h, n + 1);
        return 0;
    }
    static int (*real)(char *, size_t) = NULL;
    if (!real)
        real = (int (*)(char *, size_t))dlsym(RTLD_NEXT, "gethostname");
    return real ? real(name, len) : -1;
}
