/*
 * Copyright 2023 The DAPHNE Consortium
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <api/daphnelib/DaphneLibResult.h>
#include <api/internal/daphne_internal.h>
#include <cstring>

/**
 * @brief This is *the* DaphneLibResult instance.
 */
DaphneLibResult daphneLibRes;

/**
 * @brief Returns the result of a DaphneLib invocation.
 */
extern "C" DaphneLibResult getResult() { return daphneLibRes; }

/**
 * @brief Invokes DAPHNE with the specified DaphneDSL script, path to lib and arguments
 * dir.
 */
extern "C" int daphne_args(const char *libDirPath, const char *scriptPath, const size_t arg_count, const char **args) {
    // argv: [arg_count + 4]string = ["daphne", ...args, "--libdir", libDirPath, scriptPath]
    int argc = arg_count + 4;
    const char **argv = (const char **)malloc(sizeof(char *) * argc);

    const char *default_argv[] = {"--libdir", libDirPath, scriptPath};
    argv[0] = "daphne";
    if (arg_count > 0 && args != NULL) {
        memcpy(argv + 1, args, sizeof(char *) * arg_count);
    }
    memcpy(argv + 1 + arg_count, default_argv, sizeof(char *) * 3);

    int res = mainInternal(argc, argv, &daphneLibRes);

    free(argv);

    return res;
}

/**
 * @brief Invokes DAPHNE with the specified DaphneDSL script and path to lib
 * dir.
 */
extern "C" int daphne(const char *libDirPath, const char *scriptPath) {
    return daphne_args(libDirPath, scriptPath, 0, NULL);
}
