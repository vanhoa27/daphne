# Copyright 2024 The DAPHNE Consortium
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

CXX = g++
INCLUDES = -I/usr/local/include/ -I../../../src/ -I.

libGemm.so: gemm.o
	$(CXX) -shared gemm.o -o gemm.so

gemm.o: gemm.cpp
	$(CXX) -c -fPIC gemm.cpp $(INCLUDES) -std=c++17 -O3 -mavx2 -o gemm.o
    
clean:
	rm -f gemm.o gemm.so
