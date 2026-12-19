// M13: JSON reader tests (src/content/json.hpp).
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <string_view>

#include "content/json.hpp"
#include "test.hpp"

namespace {

using tv::content::JsonValue;
using tv::content::kJsonMaxDepth;
using tv::content::parseJson;

constexpr const char* kOk = "<ok>";

// Parse result as a string: kOk on success, else the error message.
std::string resultOf(std::string_view text) {
    JsonValue v;
    std::string err;
    if (parseJson(text, v, &err))
        return kOk;
    return err;
}

bool parses(std::string_view text) {
    return resultOf(text) == kOk;
}

// Builds a std::string from raw byte values (no escape processing).
std::string bytes(std::initializer_list<unsigned char> b) {
    std::string s;
    for (unsigned char c : b)
        s.push_back(static_cast<char>(c));
    return s;
}

TV_TEST(json_null_bool_number_string_literals) {
    JsonValue v;
    TV_REQUIRE(parseJson("null", v));
    TV_CHECK(v.isNull());
    TV_CHECK(v.type() == JsonValue::Type::Null);

    TV_REQUIRE(parseJson("true", v));
    TV_CHECK(v.isBool());
    TV_CHECK(v.asBool(false) == true);

    TV_REQUIRE(parseJson("false", v));
    TV_CHECK(v.isBool());
    TV_CHECK(v.asBool(true) == false);

    TV_REQUIRE(parseJson(" 42 ", v));
    TV_CHECK(v.isNumber());
    TV_CHECK(v.asNumber() == 42.0);

    TV_REQUIRE(parseJson("\"text\"", v));
    TV_CHECK(v.isString());
    TV_CHECK_EQ(v.asString(), std::string("text"));
}

TV_TEST(json_number_grammar_values) {
    JsonValue v;
    TV_REQUIRE(parseJson("0", v));
    TV_CHECK_EQ(v.asNumber(), 0.0);
    TV_REQUIRE(parseJson("-0", v));
    TV_CHECK(v.asNumber() == 0.0);
    TV_CHECK(std::signbit(v.asNumber()));
    TV_REQUIRE(parseJson("1.5", v));
    TV_CHECK_EQ(v.asNumber(), 1.5);
    TV_REQUIRE(parseJson("-2.25e3", v));
    TV_CHECK_EQ(v.asNumber(), -2250.0);
    TV_REQUIRE(parseJson("1E+2", v));
    TV_CHECK_EQ(v.asNumber(), 100.0);
    TV_REQUIRE(parseJson("1e-2", v));
    TV_CHECK(std::fabs(v.asNumber() - 0.01) < 1e-15);
    TV_REQUIRE(parseJson("123456789012", v));
    TV_CHECK_EQ(v.asNumber(), 123456789012.0);
    TV_REQUIRE(parseJson("0.1", v));
    TV_CHECK(v.asNumber() == 0.1); // correctly rounded
    TV_REQUIRE(parseJson("1.7976931348623157e308", v));
    TV_CHECK(v.asNumber() > 1.79e308);
}

TV_TEST(json_number_invalid_forms) {
    const char* bad[] = {"+1", ".5", "1.", "-", "1e", "1e+", "NaN", "Inf", "-Inf", "0x10",
                         "1.2.3", "--1", "-.5", "1e5.5", "01", "-01", "00"};
    for (const char* text : bad) {
        const std::string r = resultOf(text);
        TV_CHECK(r != kOk);
        TV_CHECK(r.rfind("json: ", 0) == 0);
    }
    TV_CHECK_EQ(resultOf("01"), std::string("json: leading zero in number at byte 1"));
    TV_CHECK_EQ(resultOf("1."), std::string("json: invalid number at byte 2"));
}

TV_TEST(json_number_out_of_range_is_error) {
    TV_CHECK_EQ(resultOf("1e400"), std::string("json: number out of range at byte 5"));
    TV_CHECK_EQ(resultOf("-1e400"), std::string("json: number out of range at byte 6"));
    TV_CHECK(parses("[1e308]"));
}

TV_TEST(json_string_simple_escapes) {
    JsonValue v;
    // JSON text: "\"\\\/\b\f\n\r\t"
    TV_REQUIRE(parseJson(R"J("\"\\\/\b\f\n\r\t")J", v));
    const std::string expected = bytes({'"', '\\', '/', '\b', '\f', '\n', '\r', '\t'});
    TV_CHECK_EQ(v.asString(), expected);
}

TV_TEST(json_string_unicode_escapes_to_utf8) {
    JsonValue v;
    // A (1 byte), e-acute (2 bytes), euro sign (3 bytes), NUL (1 byte), then 'x'.
    TV_REQUIRE(parseJson(R"J("\u0041\u00e9\u20AC\u0000x")J", v));
    const std::string expected = bytes({'A', 0xC3, 0xA9, 0xE2, 0x82, 0xAC, 0x00, 'x'});
    TV_CHECK_EQ(v.asString().size(), size_t(8));
    TV_CHECK_EQ(v.asString(), expected);

    TV_REQUIRE(parseJson(R"J("\uffff")J", v));
    TV_CHECK_EQ(v.asString(), bytes({0xEF, 0xBF, 0xBF}));
}

TV_TEST(json_string_surrogate_pair_to_utf8) {
    JsonValue v;
    // U+1F600 is D83D DE00 in UTF-16.
    TV_REQUIRE(parseJson(R"J("\uD83D\uDE00")J", v));
    TV_CHECK_EQ(v.asString(), bytes({0xF0, 0x9F, 0x98, 0x80}));
    // Lowercase hex digits, and U+10000 (the lowest pair) and U+10FFFF (the highest).
    TV_REQUIRE(parseJson(R"J("\ud800\udc00")J", v));
    TV_CHECK_EQ(v.asString(), bytes({0xF0, 0x90, 0x80, 0x80}));
    TV_REQUIRE(parseJson(R"J("\udbff\udfff")J", v));
    TV_CHECK_EQ(v.asString(), bytes({0xF4, 0x8F, 0xBF, 0xBF}));
}

TV_TEST(json_string_surrogate_errors) {
    TV_CHECK_EQ(resultOf(R"J("\uD800")J"), std::string("json: lone high surrogate at byte 7"));
    TV_CHECK_EQ(resultOf(R"J("\uDC00")J"), std::string("json: lone low surrogate at byte 7"));
    // High surrogate followed by something other than a \u escape.
    TV_CHECK_EQ(resultOf(R"J("\uD83Dx")J"), std::string("json: lone high surrogate at byte 7"));
    // High surrogate followed by a \u escape that is not a low surrogate.
    TV_CHECK_EQ(resultOf(R"J("\uD83D\u0041")J"),
                std::string("json: invalid low surrogate at byte 13"));
    // High surrogate followed by a second high surrogate.
    TV_CHECK(!parses(R"J("\uD83D\uD83D")J"));
    // Bad hex digits and short escapes.
    TV_CHECK(resultOf(R"J("\u12G4")J").rfind("json: invalid \\u escape", 0) == 0);
    TV_CHECK(resultOf(R"J("\u12")J").rfind("json: invalid \\u escape", 0) == 0);
}

TV_TEST(json_string_invalid_escape) {
    TV_CHECK_EQ(resultOf(R"J("\x41")J"), std::string("json: invalid escape at byte 2"));
    TV_CHECK_EQ(resultOf(R"J("\'")J"), std::string("json: invalid escape at byte 2"));
    TV_CHECK(!parses("\"\\\""));          // unterminated after backslash-quote
    TV_CHECK(!parses("\"\\"));         // escape at end of input
}

TV_TEST(json_string_control_characters_rejected) {
    TV_CHECK_EQ(resultOf(std::string("\"a\nb\"")), std::string("json: control character in string at byte 2"));
    TV_CHECK(!parses(std::string("\"\x01\"")));
    TV_CHECK(!parses(std::string("\"\x1f\"")));
    TV_CHECK(!parses(std::string("\"\t\"")));
    // DEL (0x7F) is not a control character for this rule.
    TV_CHECK(parses(std::string("\"\x7f\"")));
    // Control characters outside strings are plain syntax errors.
    TV_CHECK(!parses(std::string("\x01" "1")));
}

TV_TEST(json_string_bytes_copied_verbatim) {
    JsonValue v;
    // Invalid UTF-8 (lone 0xFF) and multi-byte UTF-8 are copied as they are.
    TV_REQUIRE(parseJson(std::string("\"\xff\""), v));
    TV_CHECK_EQ(v.asString(), bytes({0xFF}));
    TV_REQUIRE(parseJson(std::string("\"\xc3\xa9\""), v));
    TV_CHECK_EQ(v.asString(), bytes({0xC3, 0xA9}));
}

TV_TEST(json_unterminated_string) {
    TV_CHECK_EQ(resultOf("\"abc"), std::string("json: unterminated string at byte 4"));
}

TV_TEST(json_arrays_and_nesting) {
    JsonValue v;
    TV_REQUIRE(parseJson(" [ [1, [2, [3]]], [], {\"k\": [true, null]} ] ", v));
    TV_CHECK(v.isArray());
    TV_CHECK_EQ(v.size(), size_t(3));
    TV_CHECK_EQ(v[0].size(), size_t(2));
    TV_CHECK_EQ(v[0][1][1][0].asNumber(), 3.0);
    TV_CHECK(v[1].isArray());
    TV_CHECK_EQ(v[1].size(), size_t(0));
    TV_CHECK(v[2].isObject());
    const JsonValue* k = v[2].find("k");
    TV_REQUIRE(k != nullptr);
    TV_CHECK_EQ(k->size(), size_t(2));
    TV_CHECK(k->operator[](0).asBool(false));
}

TV_TEST(json_objects_member_order_and_find) {
    JsonValue v;
    TV_REQUIRE(parseJson(R"J({"zeta":1,"alpha":"two","mid":{"x":3},"empty":{}})J", v));
    TV_CHECK(v.isObject());
    TV_REQUIRE(v.size() == 4);
    TV_CHECK_EQ(v.member(0).first, std::string("zeta"));
    TV_CHECK_EQ(v.member(1).first, std::string("alpha"));
    TV_CHECK_EQ(v.member(2).first, std::string("mid"));
    TV_CHECK_EQ(v.member(3).first, std::string("empty"));
    TV_CHECK_EQ(v.member(1).second.asString(), std::string("two"));
    TV_CHECK(v.member(2).second.isObject());
    TV_CHECK_EQ(v.member(2).second.find("x")->asNumber(), 3.0);
    TV_CHECK(v.find("missing") == nullptr);
    TV_CHECK(v.find("") == nullptr);
    TV_CHECK(v.find("zeta") != nullptr);
    TV_CHECK(v.find("ZETA") == nullptr); // keys are case sensitive
    TV_CHECK_EQ(v.member(3).second.size(), size_t(0));
}

TV_TEST(json_duplicate_keys_kept_find_returns_first) {
    JsonValue v;
    TV_REQUIRE(parseJson(R"J({"k":1,"j":3,"k":2})J", v));
    TV_CHECK_EQ(v.size(), size_t(3));
    TV_CHECK_EQ(v.member(0).first, std::string("k"));
    TV_CHECK_EQ(v.member(2).first, std::string("k"));
    TV_CHECK_EQ(v.member(2).second.asNumber(), 2.0);
    TV_CHECK_EQ(v.find("k")->asNumber(), 1.0);
}

TV_TEST(json_find_and_size_on_other_types) {
    JsonValue v;
    TV_REQUIRE(parseJson("[1,2]", v));
    TV_CHECK(v.find("0") == nullptr);
    TV_REQUIRE(parseJson("\"str\"", v));
    TV_CHECK(v.find("x") == nullptr);
    TV_CHECK_EQ(v.size(), size_t(0));
    TV_REQUIRE(parseJson("7", v));
    TV_CHECK_EQ(v.size(), size_t(0));
}

TV_TEST(json_accessor_fallbacks) {
    JsonValue v;
    TV_REQUIRE(parseJson("\"s\"", v));
    TV_CHECK(v.asBool(true) == true);   // wrong type: fallback
    TV_CHECK(v.asNumber(7.5) == 7.5);   // wrong type: fallback
    TV_REQUIRE(parseJson("5", v));
    TV_CHECK(v.asBool(false) == false); // wrong type: fallback
    TV_CHECK(v.asString().empty());     // not a string: empty
    TV_REQUIRE(parseJson("null", v));
    TV_CHECK(v.asNumber() == 0.0);
}

TV_TEST(json_whitespace_rules) {
    TV_CHECK(parses(std::string("\t\r\n {\r\n\"a\" : [ 1 ,\t2 ] }\r\n")));
    TV_CHECK(parses("  1  "));
    // Form feed and vertical tab are not JSON whitespace.
    TV_CHECK(!parses("\f1"));
    TV_CHECK(!parses(std::string("\v1")));
    TV_CHECK(!parses(std::string("\xc2\xa0" "1"))); // no-break space
}

TV_TEST(json_empty_and_trailing_garbage) {
    TV_CHECK_EQ(resultOf(""), std::string("json: unexpected end of input at byte 0"));
    TV_CHECK_EQ(resultOf("   \n"), std::string("json: unexpected end of input at byte 4"));
    TV_CHECK_EQ(resultOf("{} x"), std::string("json: trailing characters at byte 3"));
    TV_CHECK_EQ(resultOf("1 2"), std::string("json: trailing characters at byte 2"));
    TV_CHECK_EQ(resultOf("true,"), std::string("json: trailing characters at byte 4"));
    TV_CHECK(parses("[] \n"));
}

TV_TEST(json_trailing_commas_rejected) {
    TV_CHECK_EQ(resultOf("[1,2,]"), std::string("json: unexpected character at byte 5"));
    TV_CHECK_EQ(resultOf(R"J({"a":1,})J"), std::string("json: expected string key at byte 7"));
    TV_CHECK_EQ(resultOf("[,]"), std::string("json: unexpected character at byte 1"));
    TV_CHECK_EQ(resultOf("[1,]"), std::string("json: unexpected character at byte 3"));
}

TV_TEST(json_structural_errors) {
    TV_CHECK_EQ(resultOf(R"J({"a" 1})J"), std::string("json: expected ':' at byte 5"));
    TV_CHECK_EQ(resultOf("{a:1}"), std::string("json: expected string key at byte 1"));
    TV_CHECK_EQ(resultOf("'a'"), std::string("json: unexpected character at byte 0"));
    TV_CHECK_EQ(resultOf("[1 2]"), std::string("json: expected ',' or ']' at byte 3"));
    TV_CHECK_EQ(resultOf(R"J({"a":1 "b":2})J"), std::string("json: expected ',' or '}' at byte 7"));
    TV_CHECK_EQ(resultOf("[1"), std::string("json: unterminated array at byte 2"));
    TV_CHECK_EQ(resultOf(R"J({"a":1)J"), std::string("json: unterminated object at byte 6"));
    TV_CHECK_EQ(resultOf("{"), std::string("json: unterminated object at byte 1"));
    TV_CHECK_EQ(resultOf("]"), std::string("json: unexpected character at byte 0"));
}

TV_TEST(json_literal_errors) {
    TV_CHECK_EQ(resultOf("nul"), std::string("json: invalid literal at byte 0"));
    TV_CHECK_EQ(resultOf("tru"), std::string("json: invalid literal at byte 0"));
    TV_CHECK_EQ(resultOf("[fals]"), std::string("json: invalid literal at byte 1"));
    TV_CHECK_EQ(resultOf("truex"), std::string("json: trailing characters at byte 4"));
    TV_CHECK(!parses("NULL"));
    TV_CHECK(!parses("True"));
}

TV_TEST(json_depth_limit) {
    // kJsonMaxDepth nested arrays are fine; one more is an error.
    static_assert(kJsonMaxDepth == 256, "the depth tests assume the header's limit");
    std::string ok(kJsonMaxDepth, '[');
    ok.append(kJsonMaxDepth, ']');
    TV_CHECK_EQ(resultOf(ok), std::string(kOk));

    std::string tooDeep(kJsonMaxDepth + 1, '[');
    tooDeep.append(kJsonMaxDepth + 1, ']');
    TV_CHECK_EQ(resultOf(tooDeep), std::string("json: nesting too deep at byte 256"));

    // Objects count too, and so do mixed nestings.
    std::string objs;
    for (uint32_t i = 0; i < kJsonMaxDepth; ++i)
        objs += R"J({"a":)J";
    objs += "1";
    for (uint32_t i = 0; i < kJsonMaxDepth; ++i)
        objs += "}";
    TV_CHECK_EQ(resultOf(objs), std::string(kOk));
    TV_CHECK(!parses(std::string(kJsonMaxDepth + 1, '[') + std::string(kJsonMaxDepth + 1, ']')));
}

TV_TEST(json_hostile_depth_does_not_overflow_stack) {
    const std::string hostile(200000, '[');
    TV_CHECK_EQ(resultOf(hostile), std::string("json: nesting too deep at byte 256"));
    std::string objs;
    for (int i = 0; i < 100000; ++i)
        objs += R"J({"a":)J";
    TV_CHECK(!parses(objs));
}

TV_TEST(json_bom_skipped) {
    JsonValue v;
    TV_REQUIRE(parseJson(std::string("\xEF\xBB\xBF{}"), v));
    TV_CHECK(v.isObject());
    TV_CHECK_EQ(v.size(), size_t(0));

    // A BOM alone is not a value.
    TV_CHECK_EQ(resultOf(std::string("\xEF\xBB\xBF")), std::string("json: unexpected end of input at byte 3"));
    // A BOM anywhere else is not whitespace.
    TV_CHECK_EQ(resultOf(std::string(" \xEF\xBB\xBF" "1")), std::string("json: unexpected character at byte 1"));
    // Two BOMs: only one is skipped.
    TV_CHECK_EQ(resultOf(std::string("\xEF\xBB\xBF\xEF\xBB\xBF" "1")),
                std::string("json: unexpected character at byte 3"));
}

TV_TEST(json_builders_round_trip) {
    JsonValue obj = JsonValue::makeObject({
        {"name", JsonValue::makeString("tree")},
        {"count", JsonValue::makeNumber(3.0)},
        {"flags", JsonValue::makeArray({JsonValue::makeBool(true), JsonValue::makeNull()})},
    });
    TV_CHECK(obj.isObject());
    TV_CHECK_EQ(obj.size(), size_t(3));
    TV_CHECK_EQ(obj.find("name")->asString(), std::string("tree"));
    TV_CHECK_EQ(obj.find("count")->asNumber(), 3.0);
    TV_CHECK(obj.find("flags")->isArray());
    TV_CHECK(obj.find("flags")->operator[](0).asBool(false));
    TV_CHECK(obj.find("flags")->operator[](1).isNull());
    TV_CHECK(JsonValue::makeNull().isNull());
    TV_CHECK(JsonValue::makeBool(false).isBool());
    TV_CHECK(!JsonValue::makeBool(false).asBool(true));
    TV_CHECK(JsonValue::makeNumber(0.5).isNumber());
    TV_CHECK(JsonValue::makeString("s").isString());
    TV_CHECK(JsonValue::makeArray({}).isArray());
    TV_CHECK(JsonValue::makeObject({}).isObject());
    TV_CHECK(JsonValue().isNull()); // default constructed value
}

TV_TEST(json_error_leaves_output_null) {
    JsonValue v = JsonValue::makeNumber(9.0);
    std::string err;
    TV_CHECK(!parseJson("[", v, &err));
    TV_CHECK(!err.empty());
    TV_CHECK(v.isNull() || v.type() != JsonValue::Type::Number);
    // The error pointer is optional.
    TV_CHECK(!parseJson("]", v));
}


TV_TEST(json_number_underflow_becomes_signed_zero) {
    JsonValue v;
    TV_REQUIRE(parseJson("1e-400", v));
    TV_CHECK(v.isNumber());
    TV_CHECK(v.asNumber() == 0.0);
    TV_CHECK(!std::signbit(v.asNumber()));
    TV_REQUIRE(parseJson("-1e-400", v));
    TV_CHECK(v.asNumber() == 0.0);
    TV_CHECK(std::signbit(v.asNumber()));
    TV_REQUIRE(parseJson("[0.0000001e-400, -123.5e-99999999999999999999]", v));
    TV_REQUIRE(v.size() == 2);
    TV_CHECK(v[0].asNumber() == 0.0 && !std::signbit(v[0].asNumber()));
    TV_CHECK(v[1].asNumber() == 0.0 && std::signbit(v[1].asNumber()));
}

TV_TEST(json_number_underflow_keeps_subnormals_with_sign) {
    JsonValue v;
    TV_REQUIRE(parseJson("4.9e-324", v));
    TV_CHECK(v.asNumber() > 0.0);
    TV_REQUIRE(parseJson("-4.9e-324", v));
    TV_CHECK(v.asNumber() < 0.0);
    TV_REQUIRE(parseJson("1e-310", v));
    TV_CHECK(v.asNumber() > 0.0 && v.asNumber() < 1e-300);
}

TV_TEST(json_number_overflow_by_magnitude_is_error) {
    // Overflow is decided from the decimal exponent, whatever the spelling of the number.
    TV_CHECK(!parses("0.0001e400"));
    TV_CHECK(!parses("-1e99999999999999999999"));
    TV_CHECK(!parses("[1e400]"));
    TV_CHECK(parses("1.7976931348623157e308"));
    TV_CHECK(parses("0e400"));
    TV_CHECK(parses("0.0000e-400"));
}

} // namespace
