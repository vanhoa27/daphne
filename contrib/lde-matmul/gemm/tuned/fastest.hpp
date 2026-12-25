// Written by explore/drivers.py. See choose.hpp for the meaning.
// 0.987 of the speed of the fastest driver, on average.
template <> inline constexpr Fastest FASTEST<float> = {
    {{"ppppppsspwpp", "ppppppsspwpp", "ppppppsspwpp"}, {"ddddddddpppp", "dddwpppppppp", "spwwpwwpwppp"}},
    {{"ssssssssssss", "ssssssssssss", "ssssssssssss"}, {"ddddddddpppp", "dsswswwwwwpp", "ssswswwwwwwp"}},
    {{"sssssssspppp", "sssssssspppp", "sssssssspppp"}, {"dddsspddpppp", "ssssswwwwppp", "ssswwwwwwwpp"}},
    {{"ssspsspppppp", "ssspsspppppp", "ssspsspppppp"}, {"ddddppddpppp", "dsswpwwpwppp", "ssswwwwwwwpp"}}};
// 0.986 of the speed of the fastest driver, on average.
template <> inline constexpr Fastest FASTEST<double> = {
    {{"dspppddwpssp", "dspppddwpssp", "dspppddwpssp"}, {"ddddddddpppp", "dwwwwwpppppp", "wwwwwwwppppp"}},
    {{"ssssssssssss", "ssssssssssss", "ssssssssssss"}, {"dddddwddpppp", "ssswwwwwwwpp", "ssswswwwwwwp"}},
    {{"sssssssssppp", "sssssssssppp", "sssssssssppp"}, {"ddddwwddpppp", "ssswwwwwwppp", "ssswwwwwwwpp"}},
    {{"ssspsspppppp", "ssspsspppppp", "ssspsspppppp"}, {"dddwwwddpppp", "swwwwwwppppp", "swwwwwwwwwpp"}}};
// 0.992 of the speed of the fastest driver, on average.
template <> inline constexpr Fastest FASTEST<uint32_t> = {
    {{"ppppppdpssww", "ppppppdpssww", "ppppppdpssww"}, {"dddddppppppp", "sspppppppppp", "sspwpppppppp"}},
    {{"ssspppppwdss", "ssspppppwdss", "ssspppppwdss"}, {"dssssssspppp", "sssssssppppp", "sssssppppppp"}},
    {{"sssdppssppwp", "sssdppssppwp", "sssdppssppwp"}, {"dssssssspppp", "sssssssppppp", "sssssppppppp"}},
    {{"sssddpdpwpds", "sssddpdpwpds", "sssddpdpwpds"}, {"dddppppppppp", "sssppppppppp", "sssppppppppp"}}};
// 0.993 of the speed of the fastest driver, on average.
template <> inline constexpr Fastest FASTEST<uint64_t> = {
    {{"ssssdwpsddpd", "ssssdwpsddpd", "ssssdwpsddpd"}, {"ddsppppppppp", "sspppppppppp", "swpwpwpppppp"}},
    {{"sssppddwpspd", "sssppddwpspd", "sssppddwpspd"}, {"sssssspppppp", "ssssswwppppp", "ssssswwwwwww"}},
    {{"ssspppdwwsss", "ssspppdwwsss", "ssspppdwwsss"}, {"sssssspppppp", "sssssssppppp", "ssssswwwwwpw"}},
    {{"sssdpppddpwd", "sssdpppddpwd", "sssdpppddpwd"}, {"ddpppppppppp", "sssspppppppp", "sssspwpppppp"}}};
