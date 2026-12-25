// Written by explore/drivers.py. See choose.hpp for the meaning.
// 0.983 of the speed of the fastest driver, on average.
template <> inline constexpr Fastest FASTEST<float> = {
    {"dddddddddddpppppppp", "dddddpppppppppppppp", "spppppppppppppppppp", "ppppppppppppppppppp"},
    {"dddddddddddpppppppp", "dddssswddpwwpwpwppp", "ssssssssswwwpwpwppp", "sssssswsswwwwwwwwwp"},
    {"ddddddddppppppppppp", "ddddddppppppppppppp", "sssspppppppppppwppp", "sssssssspwwwpwwwppp"}};
// 0.982 of the speed of the fastest driver, on average.
template <> inline constexpr Fastest FASTEST<double> = {
    {"ddddddddddddppppppp", "dddwdpwpwwppppppppp", "swwwpwwpwwpwppppppp", "swwwwpwwwwpwppppppp"},
    {"dddddddddsdpppppppp", "ddwwswwwwwwwwwwpppp", "ssssswwwwwwwwwwwppp", "ssssswwwwwwwwwwwwwp"},
    {"ddddddddppppppppppp", "dddddwwwwwwwppppppp", "ssssppwwwwwwppwpppp", "sswwswwwwwwwwwwwppp"}};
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
