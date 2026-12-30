// ds4_nc.h: card count. V4.1 Flash is ported to 3 cards; V4 Flash keeps its two-card build.
#pragma once
#ifndef DS4_NC
# ifdef DS41
#  define DS4_NC 3
# else
#  define DS4_NC 2
# endif
#endif
namespace ds4 {
constexpr int NC = DS4_NC;
}
