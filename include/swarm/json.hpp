#pragma once

#include <cctype>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace swarm::json {

struct Value {
    enum class Type { Null, Bool, Number, String, Array, Object };
    Type type = Type::Null;
    bool bool_val = false;
    double num_val = 0.0;
    std::string str_val;
    std::vector<Value> arr_val;
    std::map<std::string, Value> obj_val;

    bool is_null() const { return type == Type::Null; }
    bool is_bool() const { return type == Type::Bool; }
    bool is_number() const { return type == Type::Number; }
    bool is_string() const { return type == Type::String; }
    bool is_array() const { return type == Type::Array; }
    bool is_object() const { return type == Type::Object; }

    bool has(const std::string& key) const {
        return is_object() && obj_val.find(key) != obj_val.end();
    }

    const Value& at(const std::string& key) const {
        if (!is_object()) throw std::runtime_error("JSON value is not an object when accessing key: " + key);
        auto it = obj_val.find(key);
        if (it == obj_val.end()) throw std::runtime_error("Missing required JSON key: " + key);
        return it->second;
    }

    double as_number(const std::string& ctx = "") const {
        if (!is_number()) throw std::runtime_error("Expected JSON number" + (ctx.empty() ? "" : " for " + ctx));
        return num_val;
    }

    const std::string& as_string(const std::string& ctx = "") const {
        if (!is_string()) throw std::runtime_error("Expected JSON string" + (ctx.empty() ? "" : " for " + ctx));
        return str_val;
    }

    const std::vector<Value>& as_array(const std::string& ctx = "") const {
        if (!is_array()) throw std::runtime_error("Expected JSON array" + (ctx.empty() ? "" : " for " + ctx));
        return arr_val;
    }
};

class Parser {
public:
    explicit Parser(const std::string& input) : s_(input), pos_(0) {}

    Value parse() {
        skip_ws();
        Value v = parse_value();
        skip_ws();
        if (pos_ != s_.size()) {
            throw std::runtime_error("Unexpected trailing characters in JSON at offset " + std::to_string(pos_));
        }
        return v;
    }

private:
    const std::string& s_;
    size_t pos_;

    void skip_ws() {
        while (pos_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[pos_]))) ++pos_;
    }

    char peek() const {
        return pos_ < s_.size() ? s_[pos_] : '\0';
    }

    char get() {
        if (pos_ >= s_.size()) throw std::runtime_error("Unexpected end of JSON input");
        return s_[pos_++];
    }

    Value parse_value() {
        skip_ws();
        char c = peek();
        if (c == '{') return parse_object();
        if (c == '[') return parse_array();
        if (c == '"') return parse_string();
        if (c == 't') return parse_literal("true", true);
        if (c == 'f') return parse_literal("false", false);
        if (c == 'n') return parse_null();
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) return parse_number();
        throw std::runtime_error(std::string("Unexpected character '") + c + "' in JSON at offset " + std::to_string(pos_));
    }

    Value parse_object() {
        get(); // '{'
        Value v;
        v.type = Value::Type::Object;
        skip_ws();
        if (peek() == '}') {
            get();
            return v;
        }
        while (true) {
            skip_ws();
            if (peek() != '"') throw std::runtime_error("Expected string key in JSON object at offset " + std::to_string(pos_));
            std::string key = parse_string().str_val;
            skip_ws();
            if (get() != ':') throw std::runtime_error("Expected ':' after key in JSON object at offset " + std::to_string(pos_));
            skip_ws();
            v.obj_val[std::move(key)] = parse_value();
            skip_ws();
            char next = get();
            if (next == '}') break;
            if (next != ',') throw std::runtime_error("Expected ',' or '}' in JSON object at offset " + std::to_string(pos_));
        }
        return v;
    }

    Value parse_array() {
        get(); // '['
        Value v;
        v.type = Value::Type::Array;
        skip_ws();
        if (peek() == ']') {
            get();
            return v;
        }
        while (true) {
            skip_ws();
            v.arr_val.push_back(parse_value());
            skip_ws();
            char next = get();
            if (next == ']') break;
            if (next != ',') throw std::runtime_error("Expected ',' or ']' in JSON array at offset " + std::to_string(pos_));
        }
        return v;
    }

    Value parse_string() {
        get(); // '"'
        Value v;
        v.type = Value::Type::String;
        while (pos_ < s_.size()) {
            char c = get();
            if (c == '"') return v;
            if (c == '\\') {
                char esc = get();
                switch (esc) {
                    case '"': v.str_val.push_back('"'); break;
                    case '\\': v.str_val.push_back('\\'); break;
                    case '/': v.str_val.push_back('/'); break;
                    case 'b': v.str_val.push_back('\b'); break;
                    case 'f': v.str_val.push_back('\f'); break;
                    case 'n': v.str_val.push_back('\n'); break;
                    case 'r': v.str_val.push_back('\r'); break;
                    case 't': v.str_val.push_back('\t'); break;
                    default: v.str_val.push_back(esc); break;
                }
            } else {
                v.str_val.push_back(c);
            }
        }
        throw std::runtime_error("Unterminated string in JSON");
    }

    Value parse_literal(const char* lit, bool bval) {
        for (const char* p = lit; *p; ++p) {
            if (get() != *p) throw std::runtime_error(std::string("Invalid JSON literal, expected ") + lit);
        }
        Value v;
        v.type = Value::Type::Bool;
        v.bool_val = bval;
        return v;
    }

    Value parse_null() {
        const char* lit = "null";
        for (const char* p = lit; *p; ++p) {
            if (get() != *p) throw std::runtime_error("Invalid JSON literal, expected null");
        }
        return Value{};
    }

    Value parse_number() {
        const char* start = s_.c_str() + pos_;
        char* end = nullptr;
        double num = std::strtod(start, &end);
        if (end == start) throw std::runtime_error("Invalid JSON number at offset " + std::to_string(pos_));
        pos_ = static_cast<size_t>(end - s_.c_str());
        Value v;
        v.type = Value::Type::Number;
        v.num_val = num;
        return v;
    }
};

inline Value parse(const std::string& input) {
    return Parser(input).parse();
}

inline std::string escape_string(const std::string& in) {
    std::string out;
    out.reserve(in.size() + 4);
    for (char c : in) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: out.push_back(c); break;
        }
    }
    return out;
}

} // namespace swarm::json
