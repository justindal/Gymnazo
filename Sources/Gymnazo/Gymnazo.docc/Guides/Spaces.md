# Spaces

Spaces describe the set of valid actions and observations for an environment.

Every ``Env`` has:

- `env.actionSpace` (actions your agent can take)
- `env.observationSpace` (observations the environment can emit)

Both are `any Space`, and all space operations use `MLXArray`.

## Sampling and validation

All spaces conform to ``Space``:

```swift
import Gymnazo
import MLX

let space = Discrete(n: 3)      // {0, 1, 2}
var generator = SeededGenerator(seed: 0)
let action = space.sample(using: &generator)  // Returns MLXArray (scalar)
let ok = space.contains(action)

// For discrete spaces, extract the integer value when needed:
let actionInt = action.item(Int.self)  // 0, 1, or 2
```

Each call to `sample(using:)` advances the generator, so the next sample differs. Use `SystemRandomNumberGenerator()` for samples that differ on every run, or `sample(key:)` when you manage MLX random keys yourself.

For masks and weights, pass `mask:` or `probability:`:

```swift
let space = Discrete(n: 3)
var generator = SeededGenerator(seed: 0)
let allowed = space.sample(using: &generator, mask: MLXArray([Int8(1), 0, 1]))  // 0 or 2
```

## Invalid spaces

Creating a space with invalid bounds, such as `Discrete(n: 0)` or a ``Box`` whose `high` is below its `low`, stops the process instead of throwing, because the bounds are usually written in the code. Check bounds that come from a file or from user input before you create the space.

## Common space types

- ``Discrete``: discrete actions (sampled as scalar `MLXArray`)
- ``Box``: continuous tensors with per-dimension bounds
- ``MultiDiscrete`` / ``MultiBinary``: multi-dimensional discrete/binary spaces
- ``Tuple`` and ``Dict``: structured spaces (product spaces)
- ``OneOf``: a sample from exactly one of several sub-spaces
- ``TextSpace``: text samples
- ``SequenceSpace``: variable-length sequences
- ``Graph``: graph-structured samples

## OneOf

``OneOf`` matches Gymnasium's `OneOf`. Use ``OneOf/sampleOneOf(key:mask:probability:)`` for the chosen index and its value; the mask and probability pick the sub-space. ``OneOf/sample(key:mask:probability:)`` returns the packed vector `[index, value..., zeroPadding...]`, which is also its flattened form.

```swift
let space = OneOf(Discrete(n: 3), Box(low: -1, high: 1, shape: [2]))
let (index, value) = space.sampleOneOf(key: MLX.key(0))
space.containsOneOf(index: index, value: value)  // true
```

On the typed path, ``OneOfValueSpace`` uses ``OneOfValue`` and erases to `.tuple([.discrete(index), value])`.

## Graph features

``Graph`` node and edge spaces can be ``Box``, ``Discrete``, ``MultiBinary``, ``MultiDiscrete``, or the composite ``Dict``, ``Tuple`` and ``OneOf`` spaces, as in Gymnasium 1.4. Composite features are stored as packed float32 rows (the layout their `sample` returns), and flattening a graph flattens each row with the composite's own layout, so a `Dict` node with a `Discrete` key becomes a one-hot segment.

```swift
let space = Graph(
    nodeSpace: Dict(["kind": Discrete(n: 3), "position": Box(low: -1, high: 1, shape: [2])]),
    edgeSpace: Tuple(Discrete(n: 2), MultiBinary(n: 2)),
    maxNodes: 8,
    maxEdges: 16
)
let graph = space.sampleGraph(key: MLX.key(0), mask: nil, probability: nil)
space.containsGraph(graph)  // true
```

On the typed path, ``GraphValueSpace`` already accepts ``DictionaryValueSpace`` and ``TupleValueSpace`` node and edge spaces.

## Batching utilities

Gymnasium's vector space helpers are available as ``batchSpace(_:n:)``, ``iterate(space:items:)``, ``concatenate(space:items:)`` and ``createEmptyArray(space:n:)``. They work on structured samples: `MLXArray` for tensor spaces, `[Any]` for ``Tuple`` and `[String: Any]` for ``Dict``. ``unpackSample(_:space:)`` turns a packed `Dict` or `Tuple` sample into that form and ``packSample(_:space:)`` reverses it.

```swift
let space = Dict(["action": Discrete(n: 4), "position": Box(low: -1, high: 1, shape: [2])])
let samples = try (0..<8).map { try unpackSample(space.sample(key: MLX.key(UInt64($0))), space: space) }
let batch = try concatenate(space: space, items: samples)   // ["action": [8], "position": [8, 2]]
let batched = batchSpace(space, n: 8)                         // Dict(MultiDiscrete, Box [8, 2])
let perEnv = try iterate(space: space, items: batch)          // 8 samples again
```

Tensor spaces stack along a new leading axis, and ``Discrete`` batches to ``MultiDiscrete``. ``TextSpace``, ``SequenceSpace``, ``Graph`` and ``OneOf`` batch as a ``Tuple`` of copies, and their batched samples are arrays of single samples.

## Flattening

Use ``flatten_space(_:)`` to transform many structured spaces into a flat ``Box`` (when possible). ``SequenceSpace`` and ``Graph`` preserve structure and flatten their internal element/node/edge spaces.

## Topics

### Basics

- ``Space``
- ``TensorSpace``
- ``AnySpace``

### Numbers

- ``Box``
- ``Discrete``
- ``MultiDiscrete``
- ``MultiBinary``

### Text, Sequences and Graphs

- ``TextSpace``
- ``SequenceSpace``
- ``SequenceSample``
- ``AnySequenceSpace``
- ``Graph``
- ``GraphSample``
- ``AnyGraphSpace``

### Combined Spaces

- ``Dict``
- ``Tuple``
- ``OneOf``
- ``OneOfSample``
- ``packSample(_:space:)``
- ``unpackSample(_:space:)``

### Flatten Samples

- ``flatten_space(_:)``
- ``flatdim(_:)``
- ``flatten(space:sample:)``
- ``unflatten(space:flattened:)``
- ``flattenSpaceToBox(_:)``
- ``boxSpace(from:)``

### Batches

- ``batchSpace(_:n:)``
- ``batchedBox(space:numEnvs:)``
- ``iterate(space:items:)``
- ``concatenate(space:items:)``
- ``createEmptyArray(space:n:)``
