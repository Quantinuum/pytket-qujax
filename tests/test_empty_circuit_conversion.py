# Copyright Quantinuum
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

import pytest

from pytket import Circuit
from pytket.extensions.qujax import qujax_args_to_tk, tk_to_qujax_args


@pytest.mark.parametrize("width", [0, 1, 3])
def test_identity_circuit_roundtrip(width: int) -> None:
    circuit = Circuit(width)
    gates, wires, parameters, n_qubits = tk_to_qujax_args(circuit)
    assert not gates
    assert qujax_args_to_tk([], wires, parameters, n_qubits) == circuit


def test_empty_args_without_width() -> None:
    assert qujax_args_to_tk([], [], []) == Circuit()


def test_empty_gates_do_not_hide_mismatched_arguments() -> None:
    with pytest.raises(TypeError, match="matching lengths"):
        qujax_args_to_tk([], [(0,)], [], n_qubits=1)
