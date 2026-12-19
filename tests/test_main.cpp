// Runs every registered TV_TEST, or only those whose name contains argv[1].
// `--shard I/N` (as the only argument) runs the tests whose registration index is I mod N
// (CTest runs the suite as N shards so no single test process nears the CI timeout).
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "test.hpp"

int main(int argc, char** argv) {
    // Unbuffered so a hang or abort under ctest still shows the last "[ RUN ]" line. (Not
    // _IOLBF: MSVC's CRT has no line buffering and rejects it with size 0 as an invalid
    // parameter, aborting the process.)
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::string filter = argc > 1 ? argv[1] : "";
    long shard = 0;
    long shards = 1;
    if (argc > 2 && std::strcmp(argv[1], "--shard") == 0) {
        shard = std::strtol(argv[2], nullptr, 10);
        const char* slash = std::strchr(argv[2], '/');
        shards = slash ? std::strtol(slash + 1, nullptr, 10) : 0;
        if (shards <= 0 || shard < 0 || shard >= shards) {
            std::printf("bad --shard '%s' (want I/N, 0 <= I < N)\n", argv[2]);
            return 1;
        }
        filter.clear();
    }
    int ran = 0;
    int failed = 0;
    long index = -1;
    for (const tvtest::TestCase& test : tvtest::registry()) {
        ++index;
        if (index % shards != shard) continue;
        if (!filter.empty() && std::string(test.name).find(filter) == std::string::npos)
            continue;
        ++ran;
        std::printf("[ RUN ] %s\n", test.name);
        tvtest::failuresInCurrentTest() = 0;
        test.fn();
        if (tvtest::failuresInCurrentTest() == 0) {
            std::printf("[ OK ] %s\n", test.name);
        } else {
            std::printf("[ FAIL ] %s (%d failed checks)\n", test.name,
                        tvtest::failuresInCurrentTest());
            ++failed;
        }
    }
    if (ran == 0) {
        std::printf("no tests matched filter '%s' (%zu registered)\n", filter.c_str(),
                    tvtest::registry().size());
        return 1;
    }
    std::printf("%d of %d tests passed\n", ran - failed, ran);
    return failed == 0 ? 0 : 1;
}
