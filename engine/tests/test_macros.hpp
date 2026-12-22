#pragma once

#include <cstdlib>
#include <iostream>

// Always-active test assertion macro (never stripped by -DNDEBUG in Release builds).
#define CHECK(cond)                                                                         \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::cerr << "CHECK FAILED: " #cond " at " << __FILE__ << ":" << __LINE__       \
                      << "\n";                                                              \
            std::abort();                                                                   \
        }                                                                                   \
    } while (0)
