import Gymnazo

/// One kind of object along the MetroRunner track.
enum MetroRunnerPiece: Hashable {
    case train, movingTrain, platform, gate
    case rampSlope, rampTop
    case lowBarrier, highBarrier, barrierPost
    case pillar, signal, dumpster, bush, powerbox
    case coin
    case pickup(MetroRunnerEntityKind)
    case building(Int)
}

/// Where a ``MetroRunnerPiece`` goes, in meters from the point on the middle lane that the runner
/// has reached: x to the right, y up and z back toward the camera.
struct MetroRunnerPlacement: Equatable {
    var piece: MetroRunnerPiece
    /// The middle of a coin or pickup. For the rest, the bottom middle of the near side.
    var position: SIMD3<Float>
    /// The width, height and depth. Coins and pickups have a fixed size.
    var size = SIMD3<Float>(repeating: 1)
}

extension MetroRunnerPlacement {
    private static let visible = -65.0..<800.0
    private static let blockLength = 160

    static func all(for snapshot: MetroRunnerSnapshot) -> [MetroRunnerPlacement] {
        snapshot.entities.flatMap { entity($0, distance: snapshot.distance) }
            + buildings(distance: snapshot.distance)
    }

    private static func entity(
        _ entity: MetroRunnerEntitySnapshot,
        distance: Double
    ) -> [MetroRunnerPlacement] {
        let near = entity.z - distance
        guard near < visible.upperBound, near + entity.depth > visible.lowerBound else { return [] }

        /// Places a piece that covers part of the entity's height and depth.
        func box(
            _ piece: MetroRunnerPiece,
            bottom: Double = 0,
            from start: Double = 0,
            depth: Double? = nil
        ) -> MetroRunnerPlacement {
            MetroRunnerPlacement(
                piece: piece,
                position: SIMD3(Float(entity.x), Float(entity.y + bottom), Float(-near - start)),
                size: SIMD3(
                    Float(entity.width),
                    Float(entity.height - bottom),
                    Float(depth ?? entity.depth)
                )
            )
        }
        func centered(_ piece: MetroRunnerPiece) -> [MetroRunnerPlacement] {
            let height = Float(entity.y + entity.height / 2)
            let middle = Float(-near - entity.depth / 2)
            return [
                MetroRunnerPlacement(piece: piece, position: [Float(entity.x), height, middle])
            ]
        }

        switch entity.kind {
        case .train: return [box(.train)]
        case .movingTrain: return [box(.movingTrain)]
        case .platform: return [box(.platform)]
        case .gate: return [box(.gate)]
        case .jump: return [box(.lowBarrier)]
        case .roll:
            // The runner rolls through the lowest 5 units.
            return [box(.barrierPost), box(.highBarrier, bottom: min(5, entity.height / 2))]
        case .ramp:
            let run = entity.rampRun > 0 ? min(entity.rampRun, entity.depth) : entity.depth
            let slope = box(.rampSlope, depth: run)
            guard run < entity.depth else { return [slope] }
            return [slope, box(.rampTop, from: run, depth: entity.depth - run)]
        case .pillar, .unknown: return [box(.pillar)]
        case .signal: return [box(.signal)]
        case .dumpster: return [box(.dumpster)]
        case .bush: return [box(.bush)]
        case .powerbox: return [box(.powerbox)]
        case .coin: return centered(.coin)
        case .magnet, .sneakers, .multiplier, .jetpack, .mystery, .key, .pogo:
            return centered(.pickup(entity.kind))
        case .pickupAnchor: return []
        }
    }

    /// Two rows of buildings that stay in place as the runner passes them.
    private static func buildings(distance: Double) -> [MetroRunnerPlacement] {
        let first = Int((distance / Double(blockLength)).rounded(.down)) - 1
        return (first...first + 6).flatMap { block in
            [-1, 1].map { side in
                let style = abs(block * 7 + side * 3)
                let near = Double(block * blockLength) - distance
                return MetroRunnerPlacement(
                    piece: .building(style % 3),
                    position: [Float(side * 90), 0, Float(-near)],
                    size: [52, Float(45 + style * 17 % 45), 95]
                )
            }
        }
    }
}
