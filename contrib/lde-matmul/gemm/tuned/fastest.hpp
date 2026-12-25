// Written by explore/drivers.py. See choose.hpp for the meaning.
// 0.986 of the speed of the fastest driver, on average.
template <> inline constexpr Fastest FASTEST<float> = {
    {{"ppppppsspdpp", "ppppppsspdpp", "ppppppsspdpp"}, {"dddddddddddd", "dddddddppppp", "spwwdwwpwppp"}},
    {{"dddsssssssss", "dddsssssssss", "dddsssssssss"}, {"ddddddddddpp", "ddddddwdwwpp", "ssswswwwwwwp"}},
    {{"dddddddddppp", "dddddddddppp", "dddddddddppp"}, {"dddddddddddp", "ddddddwwwdpp", "ssswwwwwwwpp"}},
    {{"dddddddddppp", "dddddddddppp", "dddddddddppp"}, {"dddddddddddp", "ddddpwwdwppp", "ssswwwwwwwpp"}}};
// 0.983 of the speed of the fastest driver, on average.
template <> inline constexpr Fastest FASTEST<double> = {
    {{"sdppddddddsp", "sdppddddddsp", "sdppddddddsp"}, {"dddddddddddd", "dddwwwpppppp", "wwwwwwwppppp"}},
    {{"ddssssssssss", "ddssssssssss", "ddssssssssss"}, {"ddddddddddpp", "dddwwwwwwwpp", "ssswswwwwwwp"}},
    {{"sddddddssppp", "sddddddssppp", "sddddddssppp"}, {"dddddddddddp", "dddwwwwdwpdp", "ssswwwwwwwpp"}},
    {{"dddddddppppp", "dddddddppppp", "dddddddppppp"}, {"dddddddddddp", "dddwwwwdddpp", "swwwwwwwwwpp"}}};
// 0.992 of the speed of the fastest driver, on average.
template <> inline constexpr Fastest FASTEST<uint32_t> = {
    {{"ppppppddddwd", "ppppppddddwd", "ppppppddddwd"}, {"dddddddppppp", "ddddddpppppp", "ddpwdppppppp"}},
    {{"ssspppppwpss", "ssspppppwpss", "ssspppppwpss"}, {"dddssssspppp", "dddddssppppp", "sssssppppppp"}},
    {{"sssppddspdwp", "sssppddspdwp", "sssppddspdwp"}, {"ddsssssspppp", "ddddsdsppppp", "sssssppppppp"}},
    {{"ssdddddddddd", "ssdddddddddd", "ssdddddddddd"}, {"ddddddpppppp", "ddddddpppppp", "sssppppppppp"}}};
// 0.993 of the speed of the fastest driver, on average.
template <> inline constexpr Fastest FASTEST<uint64_t> = {
    {{"ssssswpsdspp", "ssssswpsdspp", "ssssswpsdspp"}, {"dddppppppppp", "dddppppppppp", "swpwpwpppppp"}},
    {{"sssppspwpspw", "sssppspwpspw", "sssppspwpspw"}, {"dssssspppppp", "dsssswwppppp", "ssssswwwwwww"}},
    {{"sssppppwwsss", "sssppppwwsss", "sssppppwwsss"}, {"dssssspppppp", "sssssssppppp", "ssssswwwwwpw"}},
    {{"ssspppdwdddd", "ssspppdwdddd", "ssspppdwdddd"}, {"dddppppppppp", "ddddpppppppp", "sssspwpppppp"}}};
