#pragma once
// Minimal unit-test framework (no third-party code).
//   TV_TEST(name) { ... }        registers a test function named `name`.
//   TV_CHECK(cond)               records a failure with file:line and continues.
//   TV_CHECK_EQ(a, b)            like TV_CHECK(a == b), printing both values.
//   TV_REQUIRE(cond)             records a failure and returns from the test.
// test_main.cpp runs the registered tests; argv[1] (optional) selects tests by substring.
#include <cstddef>
#include <cstdio>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

namespace tvtest {

using TestFn = void (*)();

struct TestCase {
    const char* name;
    TestFn fn;
};

inline std::vector<TestCase>& registry() {
    static std::vector<TestCase> tests;
    return tests;
}

struct Registrar {
    Registrar(const char* name, TestFn fn) { registry().push_back(TestCase{name, fn}); }
};

// Failures recorded by the test currently running.
inline int& failuresInCurrentTest() {
    static int count = 0;
    return count;
}

inline void reportFailure(const char* file, int line, const std::string& message) {
    ++failuresInCurrentTest();
    std::printf("    %s:%d: %s\n", file, line, message.c_str());
}

// Prints a value for a failed TV_CHECK_EQ: bools as true/false, enums as their underlying
// integer, pointers as addresses, types without operator<< as "<?>".
template <typename T>
std::string formatValue(const T& value) {
    std::ostringstream out;
    if constexpr (std::is_same_v<T, bool>) {
        out << (value ? "true" : "false");
    } else if constexpr (std::is_enum_v<T>) {
        // Unary plus promotes char-sized underlying types so they print as numbers.
        out << +static_cast<std::underlying_type_t<T>>(value);
    } else if constexpr (std::is_pointer_v<T>) {
        out << static_cast<const void*>(value);
    } else if constexpr (std::is_integral_v<T>) {
        out << +value; // unary plus promotes char types so they print as numbers
    } else if constexpr (requires(std::ostringstream& o, const T& v) { o << v; }) {
        out << value;
    } else {
        out << "<?>";
    }
    return out.str();
}

} // namespace tvtest

#define TV_TEST(name)                                                                      \
    static void name();                                                                    \
    [[maybe_unused]] static const ::tvtest::Registrar tv_registrar_##name(#name, &name);   \
    static void name()

#define TV_CHECK(cond)                                                                     \
    do {                                                                                   \
        if (!(cond))                                                                       \
            ::tvtest::reportFailure(__FILE__, __LINE__, std::string("CHECK failed: ") + #cond); \
    } while (0)

#define TV_CHECK_EQ(a, b)                                                                  \
    do {                                                                                   \
        const auto& tv_lhs_ = (a);                                                         \
        const auto& tv_rhs_ = (b);                                                         \
        if (!(tv_lhs_ == tv_rhs_))                                                         \
            ::tvtest::reportFailure(__FILE__, __LINE__,                                    \
                                    std::string("CHECK_EQ(" #a ", " #b ") failed: ") +     \
                                        ::tvtest::formatValue(tv_lhs_) + " != " +          \
                                        ::tvtest::formatValue(tv_rhs_));                   \
    } while (0)

#define TV_REQUIRE(cond)                                                                   \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            ::tvtest::reportFailure(__FILE__, __LINE__, std::string("REQUIRE failed: ") + #cond); \
            return;                                                                        \
        }                                                                                  \
    } while (0)
