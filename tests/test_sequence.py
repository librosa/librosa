#!/usr/bin/env python

from typing import Any, assert_type

import numpy as np
import numpy.typing as npt
import pytest

import librosa


# Core viterbi tests
def test_viterbi_example():
    # Example from https://en.wikipedia.org/wiki/Viterbi_algorithm#Example

    # States: 0 = healthy, 1 = fever
    p_init = np.asarray([0.6, 0.4])

    # state 0 = hi, state 1 = low
    transition = np.asarray([[0.7, 0.3], [0.4, 0.6]])

    # emission likelihoods
    emit_p = [
        dict(normal=0.5, cold=0.4, dizzy=0.1),
        dict(normal=0.1, cold=0.3, dizzy=0.6),
    ]

    obs = ["normal", "cold", "dizzy"]

    prob = np.asarray([np.asarray([ep[o] for o in obs]) for ep in emit_p])

    path, logp = librosa.sequence.viterbi(prob, transition, p_init=p_init, return_logp=True)

    # True maximum likelihood state
    assert np.array_equal(path, [0, 0, 1])
    assert np.isclose(logp, np.log(0.01512))

    # And check the second execution path
    path2 = librosa.sequence.viterbi(prob, transition, p_init=p_init, return_logp=False)

    assert np.array_equal(path, path2)


def test_viterbi_multichannel():
    # Example from https://en.wikipedia.org/wiki/Viterbi_algorithm#Example

    # States: 0 = healthy, 1 = fever
    p_init = np.asarray([0.6, 0.4])

    # state 0 = hi, state 1 = low
    transition = np.asarray([[0.7, 0.3], [0.4, 0.6]])

    # emission likelihoods
    emit_p = [
        dict(normal=0.5, cold=0.4, dizzy=0.1),
        dict(normal=0.1, cold=0.3, dizzy=0.6),
    ]

    obs = ["normal", "cold", "dizzy"]

    prob = np.asarray([np.asarray([ep[o] for o in obs]) for ep in emit_p])

    # Make a 3-channel stack
    prob_mc = np.stack([prob, 1 - prob, prob[:, ::-1]])
    path, logp = librosa.sequence.viterbi(prob_mc, transition, p_init=p_init, return_logp=True)

    # Check the second execution path
    path2 = librosa.sequence.viterbi(prob_mc, transition, p_init=p_init, return_logp=False)
    assert np.array_equal(path, path2)

    # Check each individual path
    path0, logp0 = librosa.sequence.viterbi(prob_mc[0], transition, p_init=p_init, return_logp=True)
    assert np.allclose(path0, path[0])
    assert np.allclose(logp0, logp[0])

    path1, logp1 = librosa.sequence.viterbi(prob_mc[1], transition, p_init=p_init, return_logp=True)
    assert np.allclose(path1, path[1])
    assert np.allclose(logp1, logp[1])

    path2, logp2 = librosa.sequence.viterbi(prob_mc[2], transition, p_init=p_init, return_logp=True)
    assert np.allclose(path2, path[2])
    assert np.allclose(logp2, logp[2])


@pytest.mark.parametrize("transition_min_prob", [None, 0, 1e-10, 0.25])
def test_viterbi_sparse(transition_min_prob):

    p_init = np.asarray([0.6, 0.4])
    transition = np.asarray([[0.7, 0.3], [0.4, 0.6]])
    emit_p = [
        dict(normal=0.5, cold=0.4, dizzy=0.1),
        dict(normal=0.1, cold=0.3, dizzy=0.6),
    ]
    obs = ["normal", "cold", "dizzy"]
    prob = np.asarray([np.asarray([ep[o] for o in obs]) for ep in emit_p])
    path, logp = librosa.sequence.viterbi(
        prob, transition, p_init=p_init, return_logp=True, transition_min_prob=transition_min_prob
    )

    ref_path, reg_logp = librosa.sequence.viterbi(
        prob, transition, p_init=p_init, return_logp=True, transition_min_prob=None
    )

    assert np.array_equal(path, ref_path)
    assert np.isclose(logp, reg_logp)


def test_viterbi_negative_minprob():
    p_init = np.asarray([0.6, 0.4])
    transition = np.asarray([[0.7, 0.3], [0.4, 0.6]])
    emit_p = [
        dict(normal=0.5, cold=0.4, dizzy=0.1),
        dict(normal=0.1, cold=0.3, dizzy=0.6),
    ]
    obs = ["normal", "cold", "dizzy"]
    prob = np.asarray([np.asarray([ep[o] for o in obs]) for ep in emit_p])
    with pytest.raises(librosa.ParameterValueError):
        librosa.sequence.viterbi(prob, transition, p_init=p_init, return_logp=True, transition_min_prob=-1)


def test_viterbi_discriminative_negative_minprob():
    transition = np.asarray([[0.75, 0.25], [0.25, 0.75]])
    p_joint = np.asarray([[0.25, 0.25], [0.1, 0.4]])
    p_obs_marginal = p_joint.sum(axis=0)
    p_state_marginal = p_joint.sum(axis=1)
    p_init = p_state_marginal
    p_state_given_obs = (p_joint / p_obs_marginal).T
    seq = [1, 1, 0, 1, 1, 1, 0, 0]
    prob_d = np.asarray([p_state_given_obs[i] for i in seq]).T

    with pytest.raises(librosa.ParameterValueError):
        librosa.sequence.viterbi_discriminative(
            prob_d, transition, p_state=p_state_marginal, p_init=p_init, return_logp=True, transition_min_prob=-1
        )


def test_viterbi_sparse_fail():
    p_init = np.asarray([0.6, 0.4])
    transition = np.asarray([[0.7, 0.3], [0.4, 0.6]])
    emit_p = [
        dict(normal=0.5, cold=0.4, dizzy=0.1),
        dict(normal=0.1, cold=0.3, dizzy=0.6),
    ]
    obs = ["normal", "cold", "dizzy"]
    prob = np.asarray([np.asarray([ep[o] for o in obs]) for ep in emit_p])
    # This threshold is above all transition probabilities into state 1
    # so the algorithm should raise an error about disconnected states
    with pytest.raises(librosa.ParameterValueError):
        librosa.sequence.viterbi(prob, transition, p_init=p_init, return_logp=True, transition_min_prob=0.65)


def test_viterbi_init():
    # Example from https://en.wikipedia.org/wiki/Viterbi_algorithm#Example

    # States: 0 = healthy, 1 = fever
    p_init = np.asarray([0.5, 0.5])

    # state 0 = hi, state 1 = low
    transition = np.asarray([[0.7, 0.3], [0.4, 0.6]])

    # emission likelihoods
    emit_p = [
        dict(normal=0.5, cold=0.4, dizzy=0.1),
        dict(normal=0.1, cold=0.3, dizzy=0.6),
    ]

    obs = ["normal", "cold", "dizzy"]

    prob = np.asarray([np.asarray([ep[o] for o in obs]) for ep in emit_p])

    path1, logp1 = librosa.sequence.viterbi(prob, transition, p_init=p_init, return_logp=True)

    path2, logp2 = librosa.sequence.viterbi(prob, transition, return_logp=True)

    assert np.array_equal(path1, path2)
    assert logp1 == logp2


@pytest.mark.parametrize(
    "trans",
    [
        np.ones((3, 3), dtype=float),
        np.ones((3, 2), dtype=float),
        np.ones((2, 2), dtype=float),
        np.asarray([[1, 1, -1], [1, 1, -1], [1, 1, -1]], dtype=float),
    ],
    ids=["sum!=1", "not square", "too small", "negative"],
)
def test_viterbi_bad_transition(trans, rng):
    x = rng.random(size=(3, 5))
    with pytest.raises(librosa.ParameterValueError):
        librosa.sequence.viterbi(x, trans)


@pytest.mark.parametrize("trans", [np.ones((3, 3), dtype=float) / 3.0])
@pytest.mark.parametrize(
    "p_init",
    [
        np.ones(3, dtype=float),
        np.ones(4, dtype=float) / 4.0,
        np.asarray([1, 1, -1], dtype=float),
    ],
    ids=["sum!=1", "wrong size", "negative"],
)
def test_viterbi_bad_init(trans, p_init, rng):
    x = rng.random(size=(3, 5))
    with pytest.raises(librosa.ParameterValueError):
        librosa.sequence.viterbi(x, trans, p_init=p_init)


@pytest.mark.parametrize("trans", [np.ones((3, 3), dtype=float) / 3])
@pytest.mark.parametrize(
    "offset",
    [2, -1],
    ids=["p>1", "p<0"],
)
def test_viterbi_bad_obs(trans, offset, rng):
    x = rng.random(size=(3, 5)) + offset
    with pytest.raises(librosa.ParameterValueError):
        librosa.sequence.viterbi(x, trans)


# Discriminative viterbi
@pytest.mark.parametrize("transition_min_prob", [None, 1e-3])
def test_viterbi_discriminative_example(transition_min_prob):
    # A pre-baked example with coin tosses

    transition = np.asarray([[0.75, 0.25], [0.25, 0.75]])

    # Joint XY model
    p_joint = np.asarray([[0.25, 0.25], [0.1, 0.4]])

    # marginals
    p_obs_marginal = p_joint.sum(axis=0)
    p_state_marginal = p_joint.sum(axis=1)

    p_init = p_state_marginal

    # Make the Y|X distribution
    p_state_given_obs = (p_joint / p_obs_marginal).T

    # Let's make a test observation sequence
    seq = [1, 1, 0, 1, 1, 1, 0, 0]

    # Then our conditional probability table can be constructed directly as
    prob_d = np.asarray([p_state_given_obs[i] for i in seq]).T

    path, _logp = librosa.sequence.viterbi_discriminative(
        prob_d,
        transition,
        p_state=p_state_marginal,
        p_init=p_init,
        return_logp=True,
        transition_min_prob=transition_min_prob,
    )

    # Pre-computed optimal path, determined by brute-force search
    assert np.array_equal(path, [1, 1, 1, 1, 1, 1, 0, 0])

    # And check the second code path
    path2 = librosa.sequence.viterbi_discriminative(
        prob_d,
        transition,
        p_state=p_state_marginal,
        p_init=p_init,
        return_logp=False,
        transition_min_prob=transition_min_prob,
    )
    assert np.array_equal(path, path2)


def test_viterbi_discriminative_multi():
    # A pre-baked example with coin tosses

    transition = np.asarray([[0.75, 0.25], [0.25, 0.75]])

    # Joint XY model
    p_joint = np.asarray([[0.25, 0.25], [0.1, 0.4]])

    # marginals
    p_obs_marginal = p_joint.sum(axis=0)
    p_state_marginal = p_joint.sum(axis=1)

    p_init = p_state_marginal

    # Make the Y|X distribution
    p_state_given_obs = (p_joint / p_obs_marginal).T

    # Let's make a test observation sequence
    seq = [1, 1, 0, 1, 1, 1, 0, 0]

    # Then our conditional probability table can be constructed directly as
    prob_d = np.asarray([p_state_given_obs[i] for i in seq]).T

    # Make a three-channel stack
    prob_mc = np.stack([prob_d, 1 - prob_d, prob_d[:, ::-1]])
    path, logp = librosa.sequence.viterbi_discriminative(
        prob_mc, transition, p_state=p_state_marginal, p_init=p_init, return_logp=True
    )

    # Check the second code path
    path2 = librosa.sequence.viterbi_discriminative(
        prob_mc, transition, p_state=p_state_marginal, p_init=p_init, return_logp=False
    )
    assert np.array_equal(path, path2)

    path0, logp0 = librosa.sequence.viterbi_discriminative(
        prob_mc[0],
        transition,
        p_state=p_state_marginal,
        p_init=p_init,
        return_logp=True,
    )
    assert np.allclose(path0, path[0])
    assert np.allclose(logp0, logp[0])

    path1, logp1 = librosa.sequence.viterbi_discriminative(
        prob_mc[1],
        transition,
        p_state=p_state_marginal,
        p_init=p_init,
        return_logp=True,
    )
    assert np.allclose(path1, path[1])
    assert np.allclose(logp1, logp[1])

    path2, logp2 = librosa.sequence.viterbi_discriminative(
        prob_mc[2],
        transition,
        p_state=p_state_marginal,
        p_init=p_init,
        return_logp=True,
    )
    assert np.allclose(path2, path[2])
    assert np.allclose(logp2, logp[2])


def test_viterbi_discriminative_example_init():
    # A pre-baked example with coin tosses

    transition = np.asarray([[0.75, 0.25], [0.25, 0.75]])

    # Joint XY model
    p_joint = np.asarray([[0.25, 0.25], [0.1, 0.4]])

    # marginals
    p_obs_marginal = p_joint.sum(axis=0)
    p_state_marginal = p_joint.sum(axis=1)

    p_init = np.asarray([0.5, 0.5])

    # Make the Y|X distribution
    p_state_given_obs = (p_joint / p_obs_marginal).T

    # Let's make a test observation sequence
    seq = [1, 1, 0, 1, 1, 1, 0, 0]

    # Then our conditional probability table can be constructed directly as
    prob_d = np.asarray([p_state_given_obs[i] for i in seq]).T

    path, logp = librosa.sequence.viterbi_discriminative(
        prob_d, transition, p_state=p_state_marginal, p_init=p_init, return_logp=True
    )
    path2, logp2 = librosa.sequence.viterbi_discriminative(
        prob_d, transition, p_state=p_state_marginal, return_logp=True
    )
    assert np.array_equal(path, path2)
    assert np.allclose(logp, logp2)


@pytest.fixture(scope="module")
def x_disc(rng_mod):
    x = rng_mod.random(size=(3, 5)) ** 2
    x /= x.sum(axis=0, keepdims=True)
    return x


@pytest.mark.parametrize(
    "trans",
    [
        np.ones((3, 3), dtype=float),
        np.ones((3, 2), dtype=float) * 0.5,
        np.ones((2, 2), dtype=float) * 0.5,
        np.asarray([[1, 1, -1], [1, 1, -1], [1, 1, -1]], dtype=float),
    ],
    ids=["sum>1", "bad shape", "too small", "negative"],
)
def test_viterbi_discriminative_bad_transition(x_disc, trans):
    with pytest.raises(librosa.ParameterValueError):
        librosa.sequence.viterbi_discriminative(x_disc, trans)


@pytest.mark.parametrize("trans", [np.ones((3, 3), dtype=float) / 3])
@pytest.mark.parametrize(
    "p_init",
    [
        np.ones(3, dtype=float),
        np.ones(4, dtype=float) / 4.0,
        np.asarray([1, 1, -1], dtype=float),
    ],
    ids=["sum>1", "too many states", "negative"],
)
def test_viterbi_discriminative_bad_init(p_init, trans, x_disc):
    with pytest.raises(librosa.ParameterValueError):
        librosa.sequence.viterbi_discriminative(x_disc, trans, p_init=p_init)


@pytest.mark.parametrize("trans", [np.ones((3, 3), dtype=float) / 3])
@pytest.mark.parametrize(
    "p_state",
    [
        np.ones(3, dtype=float),
        np.ones(4, dtype=float) / 4.0,
        np.asarray([1, 1, -1], dtype=float),
    ],
    ids=["sum>1", "too many states", "negative"],
)
def test_viterbi_discriminative_bad_marginal(x_disc, trans, p_state):
    with pytest.raises(librosa.ParameterValueError):
        librosa.sequence.viterbi_discriminative(x_disc, trans, p_state=p_state)


@pytest.mark.parametrize("trans", [np.ones((3, 3), dtype=float) / 3])
@pytest.mark.parametrize(
    "x",
    [
        np.zeros((3, 5), dtype=float),
        np.ones((3, 5), dtype=float),
        np.asarray([[1, 1, -1], [0, 0, 1], [0, 0, 0]], dtype=float),
    ],
    ids=["zeros", "ones", "neg"],
)
def test_viterbi_discriminative_bad_obs(x, trans):
    with pytest.raises(librosa.ParameterValueError):
        librosa.sequence.viterbi_discriminative(x, trans)


# Multi-label viterbi
def test_viterbi_binary_example():

    # 0 stays 0,
    # 1 is uninformative
    transition = np.asarray([[0.9, 0.1], [0.5, 0.5]])

    # Initial state distribution
    p_init = np.asarray([0.25, 0.75])

    p_binary = np.asarray([0.25, 0.5, 0.75, 0.1, 0.1, 0.8, 0.9])

    p_full = np.vstack((1 - p_binary, p_binary))

    # Compute the viterbi_binary result for one class
    path, logp = librosa.sequence.viterbi_binary(
        p_binary, transition, p_state=p_init[1:], p_init=p_init[1:], return_logp=True
    )

    # And the full multi-label result
    path_c, logp_c = librosa.sequence.viterbi_binary(
        p_full, transition, p_state=p_init, p_init=p_init, return_logp=True
    )
    path_c2 = librosa.sequence.viterbi_binary(p_full, transition, p_state=p_init, p_init=p_init, return_logp=False)

    # Check that the single and multilabel cases agree
    assert np.allclose(logp, logp_c[1])
    assert np.array_equal(path[0], path_c[1])
    assert np.array_equal(path_c, path_c2)

    # And do an explicit multi-class comparison
    path_d, logp_d = librosa.sequence.viterbi_discriminative(
        p_full, transition, p_state=p_init, p_init=p_init, return_logp=True
    )
    assert np.allclose(logp[0], logp_d)
    assert np.array_equal(path[0], path_d)


def test_viterbi_binary_multi():

    # 0 stays 0,
    # 1 is uninformative
    transition = np.asarray([[0.9, 0.1], [0.5, 0.5]])

    # Initial state distribution
    p_init = np.asarray([0.25, 0.75])

    p_binary = np.asarray([[0.25, 0.5, 0.75, 0.1, 0.1, 0.8, 0.9]])

    # Make a three-channel stack
    p_mc = np.stack([p_binary, 1 - p_binary, p_binary[::-1]])

    path, logp = librosa.sequence.viterbi_binary(
        p_mc, transition, p_state=p_init[1:], p_init=p_init[1:], return_logp=True
    )
    path2 = librosa.sequence.viterbi_binary(
        p_mc,
        transition,
        p_state=p_init[1:],
        p_init=p_init[1:],
    )

    # Verify that both branches agree on path
    assert np.array_equal(path, path2)

    # Check each channel independently
    for i in range(len(p_mc)):
        pi, logpi = librosa.sequence.viterbi_binary(
            p_mc[i], transition, p_state=p_init[1:], p_init=p_init[1:], return_logp=True
        )
        assert np.array_equal(path[i], pi)
        assert np.array_equal(path[i].shape, pi.shape)
        assert np.allclose(logpi, logp[i])


def test_viterbi_binary_example_init():

    # 0 stays 0,
    # 1 is uninformative
    transition = np.asarray([[0.9, 0.1], [0.5, 0.5]])

    # Initial state distribution
    p_init = np.asarray([0.5, 0.5])

    p_binary = np.asarray([0.25, 0.5, 0.75, 0.1, 0.1, 0.8, 0.9])

    p_full = np.vstack((1 - p_binary, p_binary))

    # And the full multi-label result
    path_c, logp_c = librosa.sequence.viterbi_binary(
        p_full, transition, p_state=p_init, p_init=p_init, return_logp=True
    )
    path_c2, logp_c2 = librosa.sequence.viterbi_binary(p_full, transition, p_state=p_init, return_logp=True)

    # Check that the single and multilabel cases agree
    assert np.allclose(logp_c, logp_c2)
    assert np.array_equal(path_c, path_c2)


@pytest.fixture(scope="module")
def x_data(rng_mod):
    return rng_mod.random(size=(3, 5))


@pytest.mark.parametrize(
    "trans",
    [
        np.ones((2, 2), dtype=float),
        np.ones((3, 3), dtype=float) / 3,
        np.ones((3, 5, 5), dtype=float),
        np.asarray([[2, -1], [2, -1]]),
    ],
    ids=["sum>1", "wrong size", "wrong shape", "negative"],
)
def test_viterbi_binary_bad_transition(x_data, trans):
    with pytest.raises(librosa.ParameterValueError):
        librosa.sequence.viterbi_binary(x_data, trans)


@pytest.mark.parametrize("trans", [np.ones((2, 2), dtype=float) * 0.5])
@pytest.mark.parametrize(
    "p_init",
    [2 * np.ones(3, dtype=float), np.ones(4, dtype=float), -np.ones(3, dtype=float)],
    ids=["too big", "wrong shape", "negative"],
)
def test_viterbi_binary_bad_init(x_data, trans, p_init):
    with pytest.raises(librosa.ParameterValueError):
        librosa.sequence.viterbi_binary(x_data, trans, p_init=p_init)


@pytest.mark.parametrize("trans", [np.ones((2, 2), dtype=float) * 0.5])
@pytest.mark.parametrize(
    "p_state",
    [2 * np.ones(3, dtype=float), np.ones(4, dtype=float), -np.ones(3, dtype=float)],
    ids=["too big", "bad shape", "negative"],
)
def test_viterbi_binary_bad_marginal(p_state, trans, x_data):
    with pytest.raises(librosa.ParameterValueError):
        librosa.sequence.viterbi_binary(x_data, trans, p_state=p_state)


@pytest.mark.parametrize("trans", [np.ones((2, 2), dtype=float) * 0.5])
@pytest.mark.parametrize(
    "x",
    [-np.ones((3, 5), dtype=float), 2 * np.ones((3, 5), dtype=float)],
    ids=["non-positive", "too big"],
)
def test_viterbi_binary_bad_obs(x, trans):
    with pytest.raises(librosa.ParameterValueError):
        librosa.sequence.viterbi_binary(x, trans)


# Transition operator constructors
@pytest.mark.parametrize("n", range(1, 4))
def test_trans_uniform(n):
    A = librosa.sequence.transition_uniform(n)
    assert A.shape == (n, n)
    assert np.allclose(A, 1.0 / n)


@pytest.mark.parametrize("n", [0, None])
def test_trans_uniform_badshape(n):
    with pytest.raises(librosa.ParameterValueError):
        librosa.sequence.transition_uniform(n)


@pytest.mark.parametrize("n,p", [(2, 0.5), (3, 0.5), (3, [0.8, 0.7, 0.5])])
def test_trans_loop(n, p):
    A = librosa.sequence.transition_loop(n, p)

    # Right shape
    assert A.shape == (n, n)
    # diag is correct
    assert np.allclose(np.diag(A), p)

    # we have well-formed distributions
    assert np.all(A >= 0)
    assert np.allclose(A.sum(axis=1), 1)


@pytest.mark.parametrize(
    "n,p",
    [(1, 0.5), (None, 0.5), (3, 1.5), (3, -0.25), (3, [0.5, 0.2])],
    ids=[
        "missing states",
        "wrong states",
        "not probability",
        "neg prob",
        "shape mismatch",
    ],
)
def test_trans_loop_fail(n, p):
    with pytest.raises(librosa.ParameterValueError):
        librosa.sequence.transition_loop(n, p)


@pytest.mark.parametrize("n,p", [(2, 0.5), (3, 0.5), (3, [0.8, 0.7, 0.5])])
def test_trans_cycle(n, p):
    A = librosa.sequence.transition_cycle(n, p)

    # Right shape
    assert A.shape == (n, n)
    # diag is correct
    assert np.allclose(np.diag(A), p)

    for i in range(n):
        assert A[i, np.mod(i + 1, n)] == 1 - A[i, i]

    # we have well-formed distributions
    assert np.all(A >= 0)
    assert np.allclose(A.sum(axis=1), 1)


@pytest.mark.parametrize(
    "n,p",
    [(1, 0.5), (None, 0.5), (3, 1.5), (3, -0.25), (3, [0.5, 0.2])],
    ids=["too few states", "wrong n_states", "p>1", "p<0", "shape mismatch"],
)
def test_trans_cycle_fail(n, p):
    with pytest.raises(librosa.ParameterValueError):
        librosa.sequence.transition_cycle(n, p)


@pytest.mark.parametrize("n", [1.5, 0])
def test_trans_local_nstates_fail(n):
    with pytest.raises(librosa.ParameterValueError):
        librosa.sequence.transition_local(n, 3)


@pytest.mark.parametrize("width", [-1, 0, [2, 3]])
def test_trans_local_width_fail(width):
    with pytest.raises(librosa.ParameterValueError):
        librosa.sequence.transition_local(5, width)


def test_trans_local_wrap_const():

    A = librosa.sequence.transition_local(5, 3, window="triangle", wrap=True)

    A_true = np.asarray(
        [
            [0.5, 0.25, 0.0, 0.0, 0.25],
            [0.25, 0.5, 0.25, 0.0, 0.0],
            [0.0, 0.25, 0.5, 0.25, 0.0],
            [0.0, 0.0, 0.25, 0.5, 0.25],
            [0.25, 0.0, 0.0, 0.25, 0.5],
        ]
    )

    assert np.allclose(A, A_true)


def test_trans_local_nowrap_const():

    A = librosa.sequence.transition_local(5, 3, window="triangle", wrap=False)

    A_true = np.asarray(
        [
            [2.0 / 3, 1.0 / 3, 0.0, 0.0, 0.0],
            [0.25, 0.5, 0.25, 0.0, 0.0],
            [0.0, 0.25, 0.5, 0.25, 0.0],
            [0.0, 0.0, 0.25, 0.5, 0.25],
            [0.0, 0.0, 0.0, 1.0 / 3, 2.0 / 3],
        ]
    )

    assert np.allclose(A, A_true)


def test_trans_local_wrap_var():

    A = librosa.sequence.transition_local(5, [2, 1, 3, 3, 2], window="ones", wrap=True)

    A_true = np.asarray(
        [
            [0.5, 0.0, 0.0, 0.0, 0.5],
            [0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0 / 3, 1.0 / 3, 1.0 / 3, 0.0],
            [0.0, 0.0, 1.0 / 3, 1.0 / 3, 1.0 / 3],
            [0.0, 0.0, 0.0, 0.5, 0.5],
        ]
    )

    assert np.allclose(A, A_true)


def test_trans_local_nowrap_var():

    A = librosa.sequence.transition_local(5, [2, 1, 3, 3, 2], window="ones", wrap=False)

    A_true = np.asarray(
        [
            [1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0 / 3, 1.0 / 3, 1.0 / 3, 0.0],
            [0.0, 0.0, 1.0 / 3, 1.0 / 3, 1.0 / 3],
            [0.0, 0.0, 0.0, 0.5, 0.5],
        ]
    )

    assert np.allclose(A, A_true)


@pytest.mark.parametrize("gap_onset", [1, np.inf])
@pytest.mark.parametrize("gap_extend", [1, np.inf])
@pytest.mark.parametrize("knight", [False, True])
@pytest.mark.parametrize("backtrack", [False, True])
def test_rqa_edge(gap_onset, gap_extend, knight, backtrack: bool):

    rec = np.asarray([[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 1, 1], [0, 0, 0, 1]])
    kwargs = dict(gap_onset=gap_onset, gap_extend=gap_extend, knight_moves=knight)

    if backtrack:
        out = librosa.sequence.rqa(rec, backtrack=backtrack, **kwargs)
        score, path = out
        __validate_rqa_results(rec, score, path, gap_onset, gap_extend, backtrack, knight)
        assert len(path) == 3
    else:
        out = librosa.sequence.rqa(rec, backtrack=backtrack, **kwargs)
        # without backtracking, make sure the output is just the score matrix
        assert out.shape == rec.shape


@pytest.mark.parametrize("gap_onset", [1, np.inf])
@pytest.mark.parametrize("gap_extend", [1, np.inf])
@pytest.mark.parametrize("knight", [False, True])
def test_rqa_empty(gap_onset, gap_extend, knight):
    rec = np.zeros((5, 5))

    score, path = librosa.sequence.rqa(
        rec,
        gap_onset=gap_onset,
        gap_extend=gap_extend,
        knight_moves=knight,
        backtrack=True,
    )

    assert score.shape == rec.shape
    assert np.allclose(score, 0)
    assert path.shape == (0, 2)


@pytest.mark.parametrize("shape", [(1, 8), (8, 1)])
@pytest.mark.parametrize("backtrack", [False, True])
def test_rqa_single_axis(shape, backtrack: bool):
    rec = np.arange(np.prod(shape), dtype=float).reshape(shape)

    if backtrack:
        score, path = librosa.sequence.rqa(rec, backtrack=backtrack)

        assert score.shape == rec.shape
        assert path.shape == (1, 2)
        assert tuple(path[0]) == np.unravel_index(np.argmax(rec), rec.shape)
    else:
        score = librosa.sequence.rqa(rec, backtrack=backtrack)
        assert score.shape == rec.shape


@pytest.mark.parametrize("gap_onset", [1, np.inf])
@pytest.mark.parametrize("gap_extend", [1, np.inf])
@pytest.mark.parametrize("knight", [False, True])
@pytest.mark.parametrize("backtrack", [False, True])
def test_rqa_interior(gap_onset, gap_extend, knight, backtrack: bool):
    rec = np.asarray([[0, 0, 0, 1], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0]])
    kwargs = dict(gap_onset=gap_onset, gap_extend=gap_extend, knight_moves=knight)

    if backtrack:
        out = librosa.sequence.rqa(rec, backtrack=backtrack, **kwargs)
        score, path = out
        __validate_rqa_results(rec, score, path, gap_onset, gap_extend, backtrack, knight)
        assert len(path) == 2
    else:
        out = librosa.sequence.rqa(rec, backtrack=backtrack, **kwargs)
        # without backtracking, make sure the output is just the score matrix
        assert out.shape == rec.shape


@pytest.mark.parametrize("gap_onset", [1, np.inf])
@pytest.mark.parametrize("gap_extend", [1, np.inf])
def test_rqa_gaps(gap_onset, gap_extend):
    rec = np.ones((5, 5))
    librosa.sequence.rqa(rec, gap_onset=gap_onset, gap_extend=gap_extend)


def test_rqa_bad_onset():
    rec = np.ones((5, 5))
    with pytest.raises(librosa.ParameterValueError):
        librosa.sequence.rqa(rec, gap_onset=-1)


def test_rqa_bad_extend():
    rec = np.ones((5, 5))
    with pytest.raises(librosa.ParameterValueError):
        librosa.sequence.rqa(rec, gap_extend=-1)


def __validate_rqa_results(rec, score, path, gap_onset, gap_extend, _backtrack, knight):
    # Test maximal end-point
    assert np.all(score[tuple(path[-1])] >= score)

    # Test non-zero start point
    assert rec[tuple(path[0])] > 0

    # If we can't have gaps, then all values must be nonzero
    if not np.isfinite(gap_onset) and not np.isfinite(gap_extend):
        assert np.all([rec[tuple(i)] > 0 for i in path])

    path_diff = np.diff(path, axis=0)
    if knight:
        for d in path_diff:
            assert np.allclose(d, (1, 1)) or np.allclose(d, (1, 2)) or np.allclose(d, (2, 1))
    else:
        # Without knight moves, only diagonal steps are allowed
        assert np.allclose(path_diff, 1)


def test_viterbi_int32_dtype():
    p_init = np.asarray([0.6, 0.4])
    transition = np.asarray([[0.7, 0.3], [0.4, 0.6]])
    prob_2d = np.asarray([[0.5, 0.4, 0.1], [0.5, 0.6, 0.9]])
    prob_3d = np.stack([prob_2d, prob_2d[:, ::-1]])

    assert librosa.sequence.viterbi(prob_2d, transition, p_init=p_init).dtype == np.int32
    assert librosa.sequence.viterbi(prob_3d, transition, p_init=p_init).dtype == np.int32
    assert librosa.sequence.viterbi_discriminative(prob_2d, transition, p_init=p_init).dtype == np.int32
    assert librosa.sequence.viterbi_discriminative(prob_3d, transition, p_init=p_init).dtype == np.int32

    trans_bin = np.array([[[0.7, 0.3], [0.4, 0.6]], [[0.8, 0.2], [0.5, 0.5]]])
    assert librosa.sequence.viterbi_binary(prob_2d, trans_bin).dtype == np.int32


def test_dtw_3d_consistency(rng):
    X = rng.standard_normal((2, 4, 12))
    Y = rng.standard_normal((2, 4, 15))
    D_3d, wp_3d = librosa.sequence.dtw(X, Y, metric="euclidean")
    D_2d, wp_2d = librosa.sequence.dtw(X.reshape(-1, 12), Y.reshape(-1, 15), metric="euclidean")
    assert np.allclose(D_3d, D_2d)
    assert np.array_equal(wp_3d, wp_2d)


def test_rqa_return_types():
    sim32 = np.eye(4, dtype=np.float32)
    score32, path32 = librosa.sequence.rqa(sim32, backtrack=True)
    assert_type(score32, np.ndarray[tuple[int, int], np.dtype[np.float32]])
    assert_type(path32, np.ndarray[tuple[int, int], np.dtype[np.uint]])
    assert score32.dtype == np.float32
    assert path32.dtype == np.uint

    score_only32 = librosa.sequence.rqa(sim32, backtrack=False)
    assert_type(score_only32, np.ndarray[tuple[int, int], np.dtype[np.float32]])
    assert score_only32.dtype == np.float32

    dyn_bt: bool = True
    res_dyn = librosa.sequence.rqa(sim32, backtrack=dyn_bt)
    assert_type(
        res_dyn,
        np.ndarray[tuple[int, int], np.dtype[np.float32]]
        | tuple[np.ndarray[tuple[int, int], np.dtype[np.float32]], np.ndarray[tuple[int, int], np.dtype[np.uint]]],
    )

    bad_score: np.ndarray[tuple[int, int], np.dtype[np.float64]] = score32  # type: ignore[assignment]
    assert bad_score.dtype == np.float32

    sim_i32 = np.eye(4, dtype=np.int32)
    score_i32, path_i32 = librosa.sequence.rqa(sim_i32, backtrack=True)
    assert_type(score_i32, np.ndarray[tuple[int, int], np.dtype[np.int32]])
    assert_type(path_i32, np.ndarray[tuple[int, int], np.dtype[np.uint]])
    assert score_i32.dtype == np.int32
    assert path_i32.dtype == np.uint

    sim_bool: npt.NDArray[np.bool] = np.eye(4, dtype=bool)
    score_bool = librosa.sequence.rqa(sim_bool, backtrack=False)
    assert_type(score_bool, np.ndarray[tuple[int, int], np.dtype[np.bool]])
    assert score_bool.dtype == np.bool_

    def _check_untyped(sim_any: np.ndarray) -> None:
        s_any, p_any = librosa.sequence.rqa(sim_any)
        assert_type(s_any, np.ndarray[tuple[int, int], np.dtype[Any]])
        assert_type(p_any, np.ndarray[tuple[int, int], np.dtype[np.uint]])
        assert s_any.dtype == sim_any.dtype

    _check_untyped(sim32)

    # Exercise np.integer start conversion in Numba-jitted __dtw_backtracking
    steps = np.zeros((4, 4), dtype=np.int_)
    wp = librosa.sequence.dtw_backtracking(steps, subseq=True, start=np.int64(2))
    assert_type(wp, np.ndarray[tuple[int, int], np.dtype[np.int_]])
    assert wp.dtype == np.int_
