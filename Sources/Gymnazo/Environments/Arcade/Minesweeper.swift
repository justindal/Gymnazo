import MLX

/// The Minesweeper puzzle: open every cell that hides no mine.
///
/// Each action opens one cell. An open cell shows how many of its neighbors are mines, and a cell
/// that touches no mine opens its neighbors too. The first cell opened is never a mine.
/// See <doc:Minesweeper-Environment>.
public struct Minesweeper: Env {
    public let actionSpace: any Space
    public let observationSpace: any Space

    public var spec: EnvSpec?
    public var renderMode: RenderMode?

    private var model: MinesweeperModel

    /// Creates the environment.
    ///
    /// - Parameters:
    ///   - renderMode: The render mode, or `nil` for none.
    ///   - width: The number of columns, from 2 to 30.
    ///   - height: The number of rows, from 2 to 30.
    ///   - mines: The number of mines. At least one cell has to be safe.
    /// - Throws: ``GymnazoError/invalidConfiguration(_:)`` when the board can't be built.
    public init(
        renderMode: RenderMode? = nil,
        width: Int = 5,
        height: Int = 5,
        mines: Int = 3
    ) throws {
        let model = try MinesweeperModel(width: width, height: height, mineCount: mines)
        self.renderMode = renderMode
        self.model = model
        self.actionSpace = Discrete(n: model.cellCount)
        self.observationSpace = Box(low: 0, high: 1, shape: [model.observationCount])
    }

    public mutating func step(_ action: MLXArray) throws -> Step {
        guard actionSpace.contains(action) else {
            throw GymnazoError.invalidAction(
                "Minesweeper expects a single integer action in 0...\(model.cellCount - 1)."
            )
        }
        let result = try model.step(action: Int(action.singletonValue(Int32.self)))
        return Step(
            obs: MLXArray(model.observation),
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
                "Minesweeper does not support reset options."
            )
        }
        model.reset(seed: seed)
        return Reset(obs: MLXArray(model.observation), info: info)
    }

    public func render() throws -> RenderOutput? {
        guard let renderMode else { return nil }
        switch renderMode {
        case .human:
            return .other(currentSnapshot)
        case .ansi:
            return .ansi(currentSnapshot.text)
        case .rgbArray:
            #if canImport(CoreGraphics)
                guard let image = MinesweeperImageRenderer.image(snapshot: currentSnapshot) else {
                    throw GymnazoError.invalidState("Minesweeper could not create a render frame.")
                }
                return .rgbArray(image)
            #else
                return nil
            #endif
        case .statePixels, .rgbArrayList, .depthArray, .depthArrayList:
            return nil
        }
    }

    private var info: Info {
        [
            "safe_cells_left": InfoValue(model.safeCellsLeft),
            "won": InfoValue(model.isWon),
            EnvInfoKey.actionMask: .array(model.actionMask.map(InfoValue.bool)),
        ]
    }

    /// The state needed to draw the current frame.
    public var currentSnapshot: MinesweeperSnapshot {
        model.snapshot
    }
}

/// What a cell of a ``Minesweeper`` board shows.
public enum MinesweeperCell: Sendable, Hashable {
    /// A cell that is still closed.
    case closed
    /// An open cell and the number of mines around it.
    case open(Int)
    /// A mine that was not opened, shown once the game is over.
    case mine
    /// The mine that ended the game.
    case openedMine
}

/// The state needed to draw a ``Minesweeper`` board.
public struct MinesweeperSnapshot: Sendable, Equatable {
    /// The number of columns.
    public let width: Int
    /// The number of rows.
    public let height: Int
    /// The number of mines on the board.
    public let mineCount: Int
    /// How many cells without a mine are still closed.
    public let safeCellsLeft: Int
    /// The cells row by row. Mines show only once the game is over.
    public let cells: [MinesweeperCell]
    /// Whether every safe cell is open or a mine was opened.
    public let isGameOver: Bool

    /// Whether every safe cell is open.
    public var isWon: Bool { safeCellsLeft == 0 }

    /// The board as text, one line per row.
    var text: String {
        (0..<height).map { row in
            cells[(row * width)..<((row + 1) * width)].map { cell in
                switch cell {
                case .closed: "#"
                case .open(0): "."
                case .open(let mines): "\(mines)"
                case .mine: "*"
                case .openedMine: "X"
                }
            }.joined(separator: " ")
        }.joined(separator: "\n")
    }
}
