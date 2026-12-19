#pragma once
// Minimal JSON reader (RFC 8259) for glTF (M13). No third-party code.
//
// Rules:
//   - Input is UTF-8. A leading UTF-8 byte-order mark (EF BB BF) is skipped. Whitespace is
//     space, tab, CR and LF only. The whole input must be exactly one value plus whitespace.
//   - Strings: the escapes \" \\ \/ \b \f \n \r \t \uXXXX; \u escapes are decoded to UTF-8,
//     a high surrogate must be followed by a \u low surrogate (else error), a lone low
//     surrogate is an error. Raw control characters (< 0x20) inside a string are an error.
//     Other bytes are copied as they are (invalid UTF-8 is not rejected).
//   - Numbers: the JSON grammar exactly (no leading '+', no leading zeros, no "NaN"/"Inf",
//     no trailing '.'), converted to double with std::from_chars (locale-independent,
//     correctly rounded). A number whose magnitude overflows double is an error; one that
//     underflows (below the smallest subnormal) becomes +0 or -0 by its sign.
//   - Objects keep their members in document order. A duplicate key is kept; find() returns
//     the first member with that key.
//   - Nesting deeper than kJsonMaxDepth arrays/objects is an error (no stack overflow on
//     hostile input). Errors report the byte offset: "json: <what> at byte N".
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tv::content {

inline constexpr uint32_t kJsonMaxDepth = 256;

class JsonValue {
public:
    enum class Type : uint8_t { Null, Bool, Number, String, Array, Object };

    JsonValue() = default;
    Type type() const { return m_type; }
    bool isNull() const { return m_type == Type::Null; }
    bool isBool() const { return m_type == Type::Bool; }
    bool isNumber() const { return m_type == Type::Number; }
    bool isString() const { return m_type == Type::String; }
    bool isArray() const { return m_type == Type::Array; }
    bool isObject() const { return m_type == Type::Object; }

    // Value accessors: the stored value if the type matches, otherwise `fallback`.
    bool asBool(bool fallback = false) const;
    double asNumber(double fallback = 0.0) const;
    const std::string& asString() const; // empty string unless isString()

    // Arrays: element count and element i (i < size(), asserted). Objects: size() is the
    // member count. Other types: size() == 0.
    size_t size() const;
    const JsonValue& operator[](size_t i) const;
    // Objects: the first member named `key`, or nullptr (also for non-objects).
    const JsonValue* find(std::string_view key) const;
    // Objects: member i (key, value) in document order (i < size(), asserted).
    const std::pair<std::string, JsonValue>& member(size_t i) const;

    // Builders (used by the parser and by tests).
    static JsonValue makeNull();
    static JsonValue makeBool(bool v);
    static JsonValue makeNumber(double v);
    static JsonValue makeString(std::string v);
    static JsonValue makeArray(std::vector<JsonValue> items);
    static JsonValue makeObject(std::vector<std::pair<std::string, JsonValue>> members);

private:
    Type m_type = Type::Null;
    bool m_bool = false;
    double m_number = 0.0;
    std::string m_string;
    std::vector<JsonValue> m_items;
    std::vector<std::pair<std::string, JsonValue>> m_members;
};

// Parses `text`. On failure returns false, leaves `out` unspecified and sets *error (if
// non-null) to "json: <what> at byte N".
bool parseJson(std::string_view text, JsonValue& out, std::string* error = nullptr);

} // namespace tv::content
