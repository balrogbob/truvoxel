#include "content/json.hpp"

#include <cassert>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace tv::content {

// ---- JsonValue accessors and builders ------------------------------------------------------

bool JsonValue::asBool(bool fallback) const {
    return m_type == Type::Bool ? m_bool : fallback;
}

double JsonValue::asNumber(double fallback) const {
    return m_type == Type::Number ? m_number : fallback;
}

const std::string& JsonValue::asString() const {
    // m_string stays empty for every other type, so this is the empty string there.
    return m_string;
}

size_t JsonValue::size() const {
    if (m_type == Type::Array)
        return m_items.size();
    if (m_type == Type::Object)
        return m_members.size();
    return 0;
}

const JsonValue& JsonValue::operator[](size_t i) const {
    assert(m_type == Type::Array && i < m_items.size());
    return m_items[i];
}

const JsonValue* JsonValue::find(std::string_view key) const {
    if (m_type != Type::Object)
        return nullptr;
    for (const auto& member : m_members) {
        if (member.first == key)
            return &member.second;
    }
    return nullptr;
}

const std::pair<std::string, JsonValue>& JsonValue::member(size_t i) const {
    assert(m_type == Type::Object && i < m_members.size());
    return m_members[i];
}

JsonValue JsonValue::makeNull() {
    return JsonValue();
}

JsonValue JsonValue::makeBool(bool v) {
    JsonValue r;
    r.m_type = Type::Bool;
    r.m_bool = v;
    return r;
}

JsonValue JsonValue::makeNumber(double v) {
    JsonValue r;
    r.m_type = Type::Number;
    r.m_number = v;
    return r;
}

JsonValue JsonValue::makeString(std::string v) {
    JsonValue r;
    r.m_type = Type::String;
    r.m_string = std::move(v);
    return r;
}

JsonValue JsonValue::makeArray(std::vector<JsonValue> items) {
    JsonValue r;
    r.m_type = Type::Array;
    r.m_items = std::move(items);
    return r;
}

JsonValue JsonValue::makeObject(std::vector<std::pair<std::string, JsonValue>> members) {
    JsonValue r;
    r.m_type = Type::Object;
    r.m_members = std::move(members);
    return r;
}

// ---- Parser ---------------------------------------------------------------------------------

namespace {

bool isDigit(char c) {
    return c >= '0' && c <= '9';
}

// For a number whose text is already valid JSON and that std::from_chars reported as out of
// range: true when its magnitude is above the double range, false when it is below it. Decided
// from the decimal exponent of the text (the order of magnitude of its first nonzero digit), so
// it does not depend on how the library reports underflow.
bool magnitudeOverflows(const char* first, const char* last) {
    const char* p = first;
    if (p != last && *p == '-')
        ++p;
    int64_t mantissaDigits = 0; // digits seen so far (integer and fraction part)
    int64_t pointPos = -1;      // digits before the decimal point, -1 while none is seen
    int64_t firstNonZero = -1;  // index of the first nonzero mantissa digit
    while (p != last && (isDigit(*p) || *p == '.')) {
        if (*p == '.') {
            pointPos = mantissaDigits;
        } else {
            if (*p != '0' && firstNonZero < 0)
                firstNonZero = mantissaDigits;
            ++mantissaDigits;
        }
        ++p;
    }
    if (pointPos < 0)
        pointPos = mantissaDigits;
    int64_t exponent = 0;
    if (p != last && (*p == 'e' || *p == 'E')) {
        ++p;
        bool negative = false;
        if (p != last && (*p == '+' || *p == '-')) {
            negative = *p == '-';
            ++p;
        }
        for (; p != last && isDigit(*p); ++p) {
            if (exponent < 1000000000)
                exponent = exponent * 10 + (*p - '0'); // saturates far beyond the double range
        }
        if (negative)
            exponent = -exponent;
    }
    if (firstNonZero < 0)
        return false; // a zero mantissa is never out of range
    // The first nonzero digit has order of magnitude pointPos + exponent - firstNonZero - 1.
    const int64_t order = pointPos + exponent - firstNonZero - 1;
    return order >= 0;
}

int hexValue(char c) {
    if (c >= '0' && c <= '9')
        return c - '0';
    if (c >= 'a' && c <= 'f')
        return c - 'a' + 10;
    if (c >= 'A' && c <= 'F')
        return c - 'A' + 10;
    return -1;
}

void appendUtf8(std::string& out, uint32_t cp) {
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

class Parser {
public:
    explicit Parser(std::string_view text) : m_s(text) {}

    bool parseDocument(JsonValue& out) {
        skipWs();
        if (atEnd())
            return fail("unexpected end of input");
        JsonValue v;
        if (!parseValue(v))
            return false;
        skipWs();
        if (!atEnd())
            return fail("trailing characters");
        out = std::move(v);
        return true;
    }

    size_t pos() const { return m_pos; }
    void setPos(size_t p) { m_pos = p; }
    const std::string& error() const { return m_error; }

private:
    bool atEnd() const { return m_pos >= m_s.size(); }
    char peek() const { return m_s[m_pos]; }

    bool fail(const char* what) {
        m_error = std::string("json: ") + what + " at byte " + std::to_string(m_pos);
        return false;
    }

    void skipWs() {
        while (!atEnd()) {
            const char c = peek();
            if (c != ' ' && c != '\t' && c != '\r' && c != '\n')
                break;
            ++m_pos;
        }
    }

    bool parseValue(JsonValue& out) {
        if (atEnd())
            return fail("unexpected end of input");
        const char c = peek();
        switch (c) {
        case '{':
            return parseObject(out);
        case '[':
            return parseArray(out);
        case '"': {
            std::string s;
            if (!parseString(s))
                return false;
            out = JsonValue::makeString(std::move(s));
            return true;
        }
        case 't':
            return parseLiteral("true", JsonValue::makeBool(true), out);
        case 'f':
            return parseLiteral("false", JsonValue::makeBool(false), out);
        case 'n':
            return parseLiteral("null", JsonValue::makeNull(), out);
        default:
            if (c == '-' || isDigit(c))
                return parseNumber(out);
            return fail("unexpected character");
        }
    }

    bool parseLiteral(std::string_view word, JsonValue value, JsonValue& out) {
        if (m_s.substr(m_pos, word.size()) != word)
            return fail("invalid literal");
        m_pos += word.size();
        out = std::move(value);
        return true;
    }

    bool parseHex4(uint32_t& v) {
        if (m_s.size() - m_pos < 4)
            return fail("invalid \\u escape");
        v = 0;
        for (int i = 0; i < 4; ++i) {
            const int h = hexValue(m_s[m_pos + i]);
            if (h < 0)
                return fail("invalid \\u escape");
            v = (v << 4) | static_cast<uint32_t>(h);
        }
        m_pos += 4;
        return true;
    }

    bool parseString(std::string& out) {
        assert(peek() == '"');
        ++m_pos;
        while (true) {
            if (atEnd())
                return fail("unterminated string");
            const char c = peek();
            if (c == '"') {
                ++m_pos;
                return true;
            }
            if (static_cast<unsigned char>(c) < 0x20)
                return fail("control character in string");
            if (c != '\\') {
                out.push_back(c);
                ++m_pos;
                continue;
            }
            ++m_pos; // backslash
            if (atEnd())
                return fail("unterminated string");
            const char e = peek();
            ++m_pos;
            switch (e) {
            case '"': out.push_back('"'); break;
            case '\\': out.push_back('\\'); break;
            case '/': out.push_back('/'); break;
            case 'b': out.push_back('\b'); break;
            case 'f': out.push_back('\f'); break;
            case 'n': out.push_back('\n'); break;
            case 'r': out.push_back('\r'); break;
            case 't': out.push_back('\t'); break;
            case 'u': {
                uint32_t cp = 0;
                if (!parseHex4(cp))
                    return false;
                if (cp >= 0xDC00 && cp <= 0xDFFF)
                    return fail("lone low surrogate");
                if (cp >= 0xD800 && cp <= 0xDBFF) {
                    if (m_s.size() - m_pos < 2 || m_s[m_pos] != '\\' || m_s[m_pos + 1] != 'u')
                        return fail("lone high surrogate");
                    m_pos += 2;
                    uint32_t lo = 0;
                    if (!parseHex4(lo))
                        return false;
                    if (lo < 0xDC00 || lo > 0xDFFF)
                        return fail("invalid low surrogate");
                    cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                }
                appendUtf8(out, cp);
                break;
            }
            default:
                --m_pos;
                return fail("invalid escape");
            }
        }
    }

    bool parseNumber(JsonValue& out) {
        const size_t start = m_pos;
        if (peek() == '-')
            ++m_pos;
        if (atEnd())
            return fail("invalid number");
        if (peek() == '0') {
            ++m_pos;
            if (!atEnd() && isDigit(peek()))
                return fail("leading zero in number");
        } else if (isDigit(peek())) {
            while (!atEnd() && isDigit(peek()))
                ++m_pos;
        } else {
            return fail("invalid number");
        }
        if (!atEnd() && peek() == '.') {
            ++m_pos;
            if (atEnd() || !isDigit(peek()))
                return fail("invalid number");
            while (!atEnd() && isDigit(peek()))
                ++m_pos;
        }
        if (!atEnd() && (peek() == 'e' || peek() == 'E')) {
            ++m_pos;
            if (!atEnd() && (peek() == '+' || peek() == '-'))
                ++m_pos;
            if (atEnd() || !isDigit(peek()))
                return fail("invalid number");
            while (!atEnd() && isDigit(peek()))
                ++m_pos;
        }
        double value = 0.0;
        const char* first = m_s.data() + start;
        const char* last = m_s.data() + m_pos;
        const auto res = std::from_chars(first, last, value);
        if (res.ec == std::errc::result_out_of_range) {
            if (magnitudeOverflows(first, last))
                return fail("number out of range");
            // Underflow. The library's value is 0 or a subnormal (which some libraries flag as
            // out of range too): keep it with the sign of the text; below the smallest subnormal
            // that is a signed zero.
            value = (*first == '-') ? -std::fabs(value) : std::fabs(value);
        } else if (res.ec != std::errc() || res.ptr != last) {
            return fail("invalid number");
        }
        out = JsonValue::makeNumber(value);
        return true;
    }

    bool enter() {
        if (m_depth + 1 > kJsonMaxDepth)
            return fail("nesting too deep");
        ++m_depth;
        return true;
    }

    bool parseArray(JsonValue& out) {
        assert(peek() == '[');
        if (!enter())
            return false;
        ++m_pos;
        std::vector<JsonValue> items;
        skipWs();
        if (!atEnd() && peek() == ']') {
            ++m_pos;
        } else {
            while (true) {
                skipWs();
                JsonValue v;
                if (!parseValue(v))
                    return false;
                items.push_back(std::move(v));
                skipWs();
                if (atEnd())
                    return fail("unterminated array");
                if (peek() == ',') {
                    ++m_pos;
                    continue;
                }
                if (peek() == ']') {
                    ++m_pos;
                    break;
                }
                return fail("expected ',' or ']'");
            }
        }
        --m_depth;
        out = JsonValue::makeArray(std::move(items));
        return true;
    }

    bool parseObject(JsonValue& out) {
        assert(peek() == '{');
        if (!enter())
            return false;
        ++m_pos;
        std::vector<std::pair<std::string, JsonValue>> members;
        skipWs();
        if (!atEnd() && peek() == '}') {
            ++m_pos;
        } else {
            while (true) {
                skipWs();
                if (atEnd())
                    return fail("unterminated object");
                if (peek() != '"')
                    return fail("expected string key");
                std::string key;
                if (!parseString(key))
                    return false;
                skipWs();
                if (atEnd() || peek() != ':')
                    return fail("expected ':'");
                ++m_pos;
                skipWs();
                JsonValue v;
                if (!parseValue(v))
                    return false;
                members.emplace_back(std::move(key), std::move(v));
                skipWs();
                if (atEnd())
                    return fail("unterminated object");
                if (peek() == ',') {
                    ++m_pos;
                    continue;
                }
                if (peek() == '}') {
                    ++m_pos;
                    break;
                }
                return fail("expected ',' or '}'");
            }
        }
        --m_depth;
        out = JsonValue::makeObject(std::move(members));
        return true;
    }

    std::string_view m_s;
    size_t m_pos = 0;
    uint32_t m_depth = 0;
    std::string m_error;
};

} // namespace

bool parseJson(std::string_view text, JsonValue& out, std::string* error) {
    // Error offsets count from the start of `text`, so a skipped BOM still counts.
    static constexpr char kBom[] = {'\xEF', '\xBB', '\xBF'};
    Parser parser(text);
    if (text.size() >= 3 && text.substr(0, 3) == std::string_view(kBom, 3))
        parser.setPos(3);
    JsonValue value;
    if (!parser.parseDocument(value)) {
        if (error)
            *error = parser.error();
        out = JsonValue();
        return false;
    }
    out = std::move(value);
    return true;
}

} // namespace tv::content
