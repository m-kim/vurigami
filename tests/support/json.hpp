#pragma once
// Test-only JSON codec. No dependency is added to the library or public API.
#include <cctype>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <variant>
#include <vector>
namespace test {
struct Json {
    using Object=std::map<std::string,Json>;
    using Array=std::vector<Json>;
    std::variant<std::nullptr_t,bool,uint64_t,double,std::string,Array,Object> value=nullptr;
    Json()=default;Json(std::nullptr_t){};Json(bool x):value(x){}
    template<class T,std::enable_if_t<std::is_integral_v<T> && !std::is_same_v<T,bool>,int> =0>
    Json(T x){if constexpr(std::is_signed_v<T>){if(x<0){value=double(x);return;}}value=uint64_t(x);}
    Json(double x):value(x){};Json(const char* x):value(std::string(x)){};Json(std::string x):value(std::move(x)){}
    Json(Array x):value(std::move(x)){};Json(Object x):value(std::move(x)){}
    bool has(const std::string& key)const{auto* p=std::get_if<Object>(&value);return p&&p->count(key);}
    const Json& at(const std::string& key)const{return std::get<Object>(value).at(key);}
    Json& operator[](const std::string& key){if(std::holds_alternative<std::nullptr_t>(value))value=Object{};return std::get<Object>(value)[key];}
    uint64_t u64()const{return std::get<uint64_t>(value);}
    uint32_t u32()const{auto n=u64();if(n>UINT32_MAX)throw std::out_of_range("uint32");return uint32_t(n);}
    double number()const{if(auto* p=std::get_if<uint64_t>(&value))return double(*p);return std::get<double>(value);}
    bool boolean()const{return std::get<bool>(value);}
    const std::string& string()const{return std::get<std::string>(value);}
    const Array& array()const{return std::get<Array>(value);}
    const Object& object()const{return std::get<Object>(value);}
    uint64_t integer(const std::string& key,uint64_t fallback)const{return has(key)?at(key).u64():fallback;}
    bool flag(const std::string& key,bool fallback)const{return has(key)?at(key).boolean():fallback;}
    std::string text(const std::string& key,const std::string& fallback)const{return has(key)?at(key).string():fallback;}
    static std::string quote(const std::string& s){std::ostringstream out;out<<'"';for(unsigned char c:s){
        if(c=='"'||c=='\\')out<<'\\'<<c;else if(c<32)out<<"\\u"<<std::hex<<std::setw(4)<<std::setfill('0')<<unsigned(c)<<std::dec;else out<<c;
    }out<<'"';return out.str();}
    std::string dump()const{
        std::ostringstream out;
        if(std::holds_alternative<std::nullptr_t>(value))out<<"null";
        else if(auto* p=std::get_if<bool>(&value))out<<(*p?"true":"false");
        else if(auto* p=std::get_if<uint64_t>(&value))out<<*p;
        else if(auto* p=std::get_if<double>(&value)){if(!std::isfinite(*p))throw std::invalid_argument("nonfinite JSON");out<<std::setprecision(17)<<*p;}
        else if(auto* p=std::get_if<std::string>(&value))out<<quote(*p);
        else if(auto* p=std::get_if<Array>(&value)){out<<'[';bool first=true;for(const auto& x:*p){if(!first)out<<',';first=false;out<<x.dump();}out<<']';}
        else {out<<'{';bool first=true;for(const auto& x:std::get<Object>(value)){if(!first)out<<',';first=false;out<<quote(x.first)<<':'<<x.second.dump();}out<<'}';}
        return out.str();
    }
    static Json parse(const std::string& source){
        struct Parser {
            const std::string& s;size_t i=0;unsigned depth=0;
            [[noreturn]]void fail()const{throw std::invalid_argument("invalid JSON at byte "+std::to_string(i));}
            void space(){while(i<s.size()&&std::isspace(static_cast<unsigned char>(s[i])))++i;}
            bool take(char c){space();if(i<s.size()&&s[i]==c){++i;return true;}return false;}
            unsigned hex(){unsigned x=0;for(int j=0;j<4;++j){if(i==s.size())fail();char c=s[i++];x*=16;if(c>='0'&&c<='9')x+=c-'0';else if(c>='a'&&c<='f')x+=c-'a'+10;else if(c>='A'&&c<='F')x+=c-'A'+10;else fail();}return x;}
            void utf8(std::string& out,unsigned c){if(c<128)out+=char(c);else if(c<2048){out+=char(192|(c>>6));out+=char(128|(c&63));}else if(c<65536){out+=char(224|(c>>12));out+=char(128|((c>>6)&63));out+=char(128|(c&63));}else {out+=char(240|(c>>18));out+=char(128|((c>>12)&63));out+=char(128|((c>>6)&63));out+=char(128|(c&63));}}
            std::string str(){if(!take('"'))fail();std::string out;while(i<s.size()){
                unsigned char c=s[i++];if(c=='"')return out;if(c<32)fail();if(c!='\\'){out+=char(c);continue;}if(i==s.size())fail();c=s[i++];
                switch(c){case '"':case '\\':case '/':out+=char(c);break;case 'b':out+='\b';break;case 'f':out+='\f';break;case 'n':out+='\n';break;case 'r':out+='\r';break;case 't':out+='\t';break;
                case 'u':{unsigned cp=hex();if(cp>=0xd800&&cp<=0xdbff){if(i+2>s.size()||s[i++]!='\\'||s[i++]!='u')fail();unsigned low=hex();if(low<0xdc00||low>0xdfff)fail();cp=0x10000+((cp-0xd800)<<10)+(low-0xdc00);}else if(cp>=0xdc00&&cp<=0xdfff)fail();utf8(out,cp);break;}default:fail();}
            }fail();}
            Json read(){space();if(i==s.size()||++depth>64)fail();Json result;
                if(s[i]=='{'){++i;Object out;if(!take('}')){do{auto key=str();if(!take(':'))fail();if(!out.emplace(key,read()).second)fail();}while(take(','));if(!take('}'))fail();}result=std::move(out);}
                else if(s[i]=='['){++i;Array out;if(!take(']')){do{out.push_back(read());}while(take(','));if(!take(']'))fail();}result=std::move(out);}
                else if(s[i]=='"')result=str();
                else if(s.compare(i,4,"true")==0){i+=4;result=true;}else if(s.compare(i,5,"false")==0){i+=5;result=false;}else if(s.compare(i,4,"null")==0){i+=4;result=nullptr;}
                else {size_t start=i;bool floating=false;if(s[i]=='-'){floating=true;++i;}if(i==s.size()||!std::isdigit(static_cast<unsigned char>(s[i])))fail();if(s[i]=='0')++i;else while(i<s.size()&&std::isdigit(static_cast<unsigned char>(s[i])))++i;
                    if(i<s.size()&&s[i]=='.'){floating=true;++i;size_t at=i;while(i<s.size()&&std::isdigit(static_cast<unsigned char>(s[i])))++i;if(at==i)fail();}
                    if(i<s.size()&&(s[i]=='e'||s[i]=='E')){floating=true;++i;if(i<s.size()&&(s[i]=='+'||s[i]=='-'))++i;size_t at=i;while(i<s.size()&&std::isdigit(static_cast<unsigned char>(s[i])))++i;if(at==i)fail();}
                    auto number=s.substr(start,i-start);if(floating){double d=std::stod(number);if(!std::isfinite(d))fail();result=d;}else result=uint64_t(std::stoull(number));}
                --depth;return result;
            }
        } parser{source};
        auto result=parser.read();parser.space();if(parser.i!=source.size())parser.fail();return result;
    }
};
} // namespace test
