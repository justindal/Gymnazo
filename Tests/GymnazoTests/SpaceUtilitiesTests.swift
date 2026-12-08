import MLX
import Testing

@testable import Gymnazo

@Suite("batchSpace, iterate, concatenate and createEmptyArray")
struct SpaceUtilitiesTests {
    @Test
    func batchesTensorSpaces() throws {
        let box = try #require(batchSpace(Box(low: -1, high: 2, shape: [3]), n: 4) as? Box)
        #expect(box.shape == [4, 3])
        #expect(box.low.asArray(Float.self).allSatisfy { $0 == -1 })

        let discrete = try #require(batchSpace(Discrete(n: 5, start: 2), n: 3) as? MultiDiscrete)
        #expect(discrete.nvec.asArray(Int32.self) == [5, 5, 5])
        #expect(discrete.start.asArray(Int32.self) == [2, 2, 2])

        let multiDiscrete = try #require(
            batchSpace(MultiDiscrete([2, 3]), n: 2) as? MultiDiscrete)
        #expect(multiDiscrete.shape == [2, 2])

        let multiBinary = try #require(batchSpace(MultiBinary(n: 3), n: 2) as? MultiBinary)
        #expect(multiBinary.shape == [2, 3])
    }

    @Test
    func batchesCompositesAndFallsBackToCopies() throws {
        let dict = try #require(
            batchSpace(Dict(["a": Discrete(n: 2), "b": Box(low: 0, high: 1, shape: [2])]), n: 3)
                as? Dict)
        #expect(dict["a"] is MultiDiscrete)
        #expect((dict["b"] as? Box)?.shape == [3, 2])

        let text = try #require(batchSpace(TextSpace(minLength: 0, maxLength: 4), n: 2) as? Tuple)
        #expect(text.spaces.count == 2)
        #expect(text.spaces.allSatisfy { $0 is TextSpace })
    }

    @Test
    func concatenateAndIterateRoundTrip() throws {
        let space = Dict([
            "action": Discrete(n: 4),
            "pair": Tuple(Box(low: -1, high: 1, shape: [2]), MultiBinary(n: 3)),
        ])
        let samples: [Any] = (0..<5).map { seed in
            try! unpackSample(space.sample(key: MLX.key(UInt64(seed))), space: space)
        }
        let batched = try concatenate(space: space, items: samples)
        let batchedSpace = batchSpace(space, n: 5)
        let parts = try #require(batched as? [String: Any])
        let actions = try #require(parts["action"] as? MLXArray)
        #expect(actions.shape == [5])
        #expect(try #require(batchedSpace as? Dict)["action"]!.contains(actions))

        let restored = try iterate(space: space, items: batched)
        #expect(restored.count == 5)
        for (original, back) in zip(samples, restored) {
            let a = try packSample(original, space: space)
            let b = try packSample(back, space: space)
            #expect(MLX.allClose(a, b).item(Bool.self))
            #expect(try #require(back as? [String: Any])["action"].map { ($0 as! MLXArray).shape } == [1])
        }
    }

    @Test
    func createsEmptyArrays() throws {
        let box = try #require(createEmptyArray(space: Box(low: 1, high: 2, shape: [2]), n: 3) as? MLXArray)
        #expect(box.shape == [3, 2])
        #expect(box.asArray(Float.self).allSatisfy { $0 == 0 })

        let tuple = try #require(
            createEmptyArray(space: Tuple(Discrete(n: 2), TextSpace(minLength: 0, maxLength: 3)), n: 2) as? [Any])
        #expect((tuple[0] as? MLXArray)?.shape == [2])
        let texts = try #require(tuple[1] as? [Any])
        #expect(texts.count == 2)
        #expect((texts[0] as? MLXArray)?.asArray(Int32.self) == [-1, -1, -1])
        #expect(TextSpace(minLength: 0, maxLength: 3).contains(texts[0] as! MLXArray))

        let graphSpace = Graph(
            nodeSpace: Box(low: 0, high: 1, shape: [2]), edgeSpace: Discrete(n: 3),
            maxNodes: 3, maxEdges: 2)
        let graphs = try #require(createEmptyArray(space: graphSpace, n: 2) as? [Any])
        let graph = try #require(graphs[0] as? GraphSample)
        #expect(graph.nodes.shape == [3, 2])
        #expect(graph.edges.shape == [2, 1])
        #expect(graphSpace.containsGraph(graph))
    }

    @Test
    func iterateRejectsWrongShape() {
        #expect(throws: GymnazoError.self) {
            try iterate(space: Box(low: 0, high: 1, shape: [2]), items: [1, 2])
        }
        #expect(throws: GymnazoError.self) {
            try iterate(space: Tuple(Discrete(n: 2)), items: [Any]())
        }
    }
}
