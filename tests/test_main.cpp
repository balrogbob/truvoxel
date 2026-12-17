// Runs every registered TV_TEST, or only those whose name contains argv[1].
#include <cstdio>
#include <string>

#include "test.hpp"

int main(int argc, char** argv) {
    // Unbuffered so a hang or abort under ctest still shows the last "[ RUN ]" line. (Not
    // _IOLBF: MSVC's CRT has no line buffering and rejects it with size 0 as an invalid
    // parameter, aborting the process.)
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const std::string filter = argc > 1 ? argv[1] : "";
    int ran = 0;
    int failed = 0;
    for (const tvtest::TestCase& test : tvtest::registry()) {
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
