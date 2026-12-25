import MLX

/// A falling-block puzzle where each action places a whole piece.
///
/// The agent picks a turn and a column, and the piece drops straight down. A full line disappears,
/// and clearing several lines with one piece earns more. The episode ends with a reward of -1 when
/// the next piece fits nowhere. See <doc:FallingBlocks-Environment>.
public struct FallingBlocks: Env {
    public let actionSpace: any Space
    public let observationSpace: any Space

    public var spec: EnvSpec?
    public var renderMode: RenderMode?

    private var model: FallingBlocksModel

    /// Creates the environment.
    ///
    /// - Parameters:
    ///   - renderMode: The render mode, or `nil` for none.
    ///   - width: The number of columns, 4 to 20.
    ///   - height: The number of rows, 4 to 40.
    ///   - observesBoard: Whether the observation holds every cell of the board instead of the
    ///     height and holes of each column.
    /// - Throws: ``GymnazoError/invalidConfiguration(_:)`` for an unsupported board size.
    public init(
        renderMode: RenderMode? = nil,
        width: Int = 6,
        height: Int = 12,
        observesBoard: Bool = false
    ) throws {
        let model = try FallingBlocksModel(
            width: width, height: height, observesBoard: observesBoard)
        self.renderMode = renderMode
        self.model = model
        self.actionSpace = Discrete(n: model.actionCount)
        self.observationSpace = Box(low: 0, high: 1, shape: [model.observationCount])
    }

    public mutating func step(_ action: MLXArray) throws -> Step {
        guard actionSpace.contains(action) else {
            throw GymnazoError.invalidAction(
                "FallingBlocks expects a single integer action in 0...\(model.actionCount - 1)."
            )
        }
        let result = try model.step(action: Int(action.singletonValue(Int32.self)))
        return Step(
            obs: MLXArray(result.observation),
            reward: result.reward,
            terminated: result.terminated,
            truncated: false,
            info: info
        )
    }

    public mutating func reset(
        seed: UInt64? = nil,
        options: EnvOptions? = nil
    ) throws -> Reset {
        guard options?.isEmpty != false else {
            throw GymnazoError.invalidConfiguration(
                "FallingBlocks does not support reset options."
            )
        }
        let observation = model.reset(seed: seed)
        return Reset(obs: MLXArray(observation), info: info)
    }

    public func render() throws -> RenderOutput? {
        guard let renderMode else { return nil }
        switch renderMode {
        case .human:
            return .other(currentSnapshot)
        case .rgbArray:
            #if canImport(CoreGraphics)
                guard let image = FallingBlocksRenderer.image(snapshot: currentSnapshot) else {
                    throw GymnazoError.invalidState(
                        "FallingBlocks could not create a render frame.")
                }
                return .rgbArray(image)
            #else
                return nil
            #endif
        case .ansi, .statePixels, .rgbArrayList, .depthArray, .depthArrayList:
            return nil
        }
    }

    private var info: Info {
        [
            "score": InfoValue(model.score),
            "lines": InfoValue(model.lines),
            "game_over": InfoValue(model.isGameOver),
            EnvInfoKey.actionMask: .array(model.actionMask.map(InfoValue.bool)),
        ]
    }

    /// The state needed to draw the current frame.
    public var currentSnapshot: FallingBlocksSnapshot {
        model.snapshot
    }
}

/// A piece of four cells in ``FallingBlocks``, named after the letter it looks like.
public enum FallingBlocksPiece: Int, CaseIterable, Sendable {
    case i, o, t, s, z, j, l
}

/// The state needed to draw a ``FallingBlocks`` board.
public struct FallingBlocksSnapshot: Sendable, Equatable {
    /// The number of columns.
    public let width: Int
    /// The number of rows.
    public let height: Int
    /// The piece that filled each cell, row by row from the top, or `nil` for empty cells.
    public let cells: [FallingBlocksPiece?]
    /// The piece the next action places.
    public let piece: FallingBlocksPiece
    /// The piece after ``piece``.
    public let nextPiece: FallingBlocksPiece
    /// The total reward for cleared lines.
    public let score: Int
    /// The number of cleared lines.
    public let lines: Int
    /// Whether ``piece`` fits nowhere.
    public let isGameOver: Bool

    /// Creates a snapshot.
    public init(
        width: Int,
        height: Int,
        cells: [FallingBlocksPiece?],
        piece: FallingBlocksPiece,
        nextPiece: FallingBlocksPiece,
        score: Int,
        lines: Int,
        isGameOver: Bool
    ) {
        self.width = width
        self.height = height
        self.cells = cells
        self.piece = piece
        self.nextPiece = nextPiece
        self.score = score
        self.lines = lines
        self.isGameOver = isGameOver
    }
}
