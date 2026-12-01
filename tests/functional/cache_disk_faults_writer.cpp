// Test-only child of cache_disk_faults_test: writes argv[2] to argv[1] and
// fsyncs it. Built like gufo, so it and the preloaded gate share one libc.
#include <fcntl.h>
#include <unistd.h>

#include <cstring>

int main(int argc, char** argv) {
  if (argc != 3)
    return 2;
  const int fd = open(argv[1], O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
  if (fd < 0)
    return 3;
  const auto size = std::strlen(argv[2]);
  if (write(fd, argv[2], size) != static_cast<ssize_t>(size) || fsync(fd) != 0)
    return 4;
  return close(fd) == 0 ? 0 : 5;
}
