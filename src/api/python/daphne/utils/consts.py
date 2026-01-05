# -------------------------------------------------------------
#
# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.
#
# Modifications Copyright 2022 The DAPHNE Consortium
#
# -------------------------------------------------------------
from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Union

if TYPE_CHECKING:
    from daphne.operator.nodes.frame import Frame
    from daphne.operator.nodes.matrix import Matrix
    from daphne.operator.nodes.scalar import Scalar
    from daphne.script_building.dag import DAGNode

VALID_INPUT_TYPES = Union["DAGNode", str, int, float, bool]
# These are the operator symbols used in DaphneDSL (not in Python).
BINARY_OPERATIONS = [
    "+",
    "-",
    "/",
    "*",
    "^",
    "%",
    "<",
    "<=",
    ">",
    ">=",
    "==",
    "!=",
    "@",
    "&&",
    "||",
]
VALID_ARITHMETIC_TYPES = Union["DAGNode", int, float]
VALID_COMPUTED_TYPES = Union["Matrix", "Frame", "Scalar"]

TMP_PATH = str(Path.home() / ".daphnelib")
os.makedirs(TMP_PATH, exist_ok=True)

DAPHNELIB_FILENAME = "libdaphnelib.so"
_PROTOTYPE_PATH_ENV_VAR_NAME = "DAPHNELIB_DIR_PATH"
PROTOTYPE_PATH = os.environ.get(_PROTOTYPE_PATH_ENV_VAR_NAME, DAPHNELIB_FILENAME)
if not PROTOTYPE_PATH:
    raise ValueError(f"Environment variable '{_PROTOTYPE_PATH_ENV_VAR_NAME}' NOT SET")

# DAPHNE value type codes.
# The values need to be updated according to the value type codes in ValueTypeCode.h as this is a 1:1 copy.
SI8_T = Literal[0]
SI8: SI8_T = 0
SI32_T = Literal[1]
SI32: SI32_T = 1
SI64_T = Literal[2]
SI64: SI64_T = 2
UI8_T = Literal[3]
UI8: UI8_T = 3
UI32_T = Literal[4]
UI32: UI32_T = 4
UI64_T = Literal[5]
UI64: UI64_T = 5
F32_T = Literal[6]
F32: F32_T = 6
F64_T = Literal[7]
F64: F64_T = 7
STR_T = Literal[8]
STR: STR_T = 8

DaphneValueTypes = Union[
    SI8_T,
    SI32_T,
    SI64_T,
    UI8_T,
    UI32_T,
    UI64_T,
    F32_T,
    F64_T,
    STR_T,
]
