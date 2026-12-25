// Written by explore/drivers.py. See choose.hpp for the meaning.
// 0.986 of the speed of the fastest driver, on average.
template <> inline constexpr Fastest FASTEST<float> = {
    {"ddddddddddddppppppp", "ddddddppppppppppppp", "spppppppppppppppppp", "ppppppppppppppppppp"},
    {"dddddddddddpppppppp", "dddsswwdwwwwwwppppp", "ssssswwswwwwwwpwppp", "ssssswwswwwwwwwwwwp"},
    {"ddddddddddddppppppp", "ddddddwpppwwpwppppp", "sssssswppwwwpwppppp", "sssssswswwwwwwwwppp"}};
// 0.985 of the speed of the fastest driver, on average.
template <> inline constexpr Fastest FASTEST<double> = {
    {"ddddddddddddppppppp", "ddddddwwwwppppppppp", "swwwpwwpwwppppppppp", "swwwwpwwwwpwppppppp"},
    {"dddddddddddpppppppp", "ddwwwwwwwwwwwwwpppp", "sswwsswwwwwwwwwwppp", "ssssswwwwwwwwwwwwwp"},
    {"dddddddddddpppppppp", "ddssswwwwwwwppppppp", "ssswswwwwwwwppwpppp", "sswwswwwwwwwwwwwwpp"}};
// 0.990 of the speed of the fastest driver, on average.
template <> inline constexpr Fastest FASTEST<uint32_t> = {
    {"dddddddddppwppppppp", "dssdppwpppppppppppp", "ssppppwpppppppppppp", "ppppppppppppppppppp"},
    {"ddssssssssssspppppp", "sssssssssspwppppppp", "sssssssssppwpwpwppp", "sssssssssppwpwpwppp"},
    {"ddddddpsppppppppppp", "dssssppsppppppppppp", "sssspppppppppppwppp", "sssssppspppwpppwppp"}};
// 0.992 of the speed of the fastest driver, on average.
template <> inline constexpr Fastest FASTEST<uint64_t> = {
    {"ddddppwppwppppppppp", "ssswppwppwppppppppp", "ssswppwppwppppppppp", "ssswppwppwppppppppp"},
    {"ssssssssssspppppppp", "ssssssssswpwppppppp", "sssssswsswswwwwwwwp", "sssssswswwwwwwwwwww"},
    {"dsdssspsppppppppppp", "ssssssssppppppppppp", "sssssspspwpwpppwppp", "ssssssssswwwppwwpwp"}};
