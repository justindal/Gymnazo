#if canImport(CoreGraphics)
    import CoreGraphics

    extension Poster {
        // MARK: Snake

        static func draw(snake snapshot: SnakeSnapshot, on canvas: FrameCanvas) {
            let cell = CGSize(
                width: canvas.size.width / CGFloat(snapshot.columns),
                height: canvas.size.height / CGFloat(snapshot.rows)
            )
            let unit = min(cell.width, cell.height)
            func center(_ cellIndex: SnakeCell) -> CGPoint {
                CGPoint(
                    x: (CGFloat(cellIndex.x) + 0.5) * cell.width,
                    y: (CGFloat(snapshot.rows - 1 - cellIndex.y) + 0.5) * cell.height
                )
            }

            canvas.background(FrameColor(hex: 0x1E4D3A))
            for row in 0..<snapshot.rows {
                for column in 0..<snapshot.columns where (row + column).isMultiple(of: 2) {
                    canvas.fill(
                        CGRect(
                            x: CGFloat(column) * cell.width, y: CGFloat(row) * cell.height,
                            width: cell.width, height: cell.height),
                        FrameColor(hex: 0x235743)
                    )
                }
            }

            if let food = snapshot.food {
                let apple = center(food)
                canvas.fill(circle: apple.offset(0, unit * 0.04), radius: unit * 0.34, red)
                canvas.fill(
                    ellipse: apple.offset(unit * 0.12, -unit * 0.34), unit * 0.15, unit * 0.08,
                    FrameColor(hex: 0x7FB069))
            }

            guard let head = snapshot.body.first else {
                canvas.score(snapshot.score)
                return
            }
            let skin = FrameColor(hex: 0xA6D75B)
            for part in snapshot.body {
                canvas.fill(circle: center(part), radius: unit * 0.35, skin)
            }
            for (part, next) in zip(snapshot.body, snapshot.body.dropFirst()) {
                canvas.line(from: center(part), to: center(next), skin, width: unit * 0.7)
            }
            let face = center(head)
            var forward = CGPoint(x: 1, y: 0)
            if snapshot.body.count > 1 {
                let neck = center(snapshot.body[1])
                forward = CGPoint(
                    x: (face.x - neck.x) / cell.width, y: (face.y - neck.y) / cell.height)
            }
            canvas.fill(circle: face, radius: unit * 0.45, skin)
            for side: CGFloat in [-1, 1] {
                let eye = face.offset(
                    (forward.x * 0.14 - forward.y * 0.2 * side) * unit,
                    (forward.y * 0.14 + forward.x * 0.2 * side) * unit
                )
                canvas.fill(circle: eye, radius: unit * 0.09, ink)
            }
            canvas.score(snapshot.score)
        }

        // MARK: Minesweeper

        private static let minesweeperTile: CGFloat = 50
        private static let minesweeperOrigin = CGPoint(x: 20, y: 46)

        static func minesweeperSize(for snapshot: MinesweeperSnapshot) -> CGSize {
            CGSize(
                width: CGFloat(snapshot.width) * minesweeperTile + minesweeperOrigin.x * 2,
                height: CGFloat(snapshot.height) * minesweeperTile + minesweeperOrigin.y + 20)
        }

        static func draw(minesweeper snapshot: MinesweeperSnapshot, on canvas: FrameCanvas) {
            canvas.background(FrameColor(hex: 0x123B47))
            let status =
                snapshot.isWon
                ? "All clear" : snapshot.isGameOver ? "Boom!" : "\(snapshot.safeCellsLeft) to open"
            canvas.text(
                status, centeredAt: CGPoint(x: canvas.size.width / 2, y: 25), size: 18,
                FrameColor(hex: 0xF5E9C8), bold: true)

            for (index, cell) in snapshot.cells.enumerated() {
                let tile = CGRect(
                    x: minesweeperOrigin.x + CGFloat(index % snapshot.width) * minesweeperTile,
                    y: minesweeperOrigin.y + CGFloat(index / snapshot.width) * minesweeperTile,
                    width: minesweeperTile, height: minesweeperTile
                ).insetBy(dx: 2.5, dy: 2.5)
                let center = CGPoint(x: tile.midX, y: tile.midY)
                switch cell {
                case .closed:
                    drawClosedTile(tile, on: canvas)
                case .open(let mines):
                    canvas.fill(roundedRect: tile, radius: 9, FrameColor(hex: 0xF5E9C8))
                    if mines > 0 {
                        canvas.text(
                            "\(mines)", centeredAt: center, size: 27, mineNumberColor(mines),
                            bold: true)
                    }
                case .mine where snapshot.isWon:
                    drawClosedTile(tile, on: canvas)
                    canvas.flag(at: center.offset(-6, 12), height: 28)
                case .mine:
                    drawClosedTile(tile, on: canvas)
                    drawMine(at: center.offset(0, -2), on: canvas)
                case .openedMine:
                    canvas.fill(roundedRect: tile, radius: 9, red)
                    drawMine(at: center, on: canvas)
                }
            }
        }

        private static func drawClosedTile(_ tile: CGRect, on canvas: FrameCanvas) {
            canvas.fill(roundedRect: tile, radius: 9, FrameColor(hex: 0x24707C))
            canvas.fill(
                roundedRect: CGRect(
                    x: tile.minX, y: tile.minY, width: tile.width, height: tile.height - 5),
                radius: 9, FrameColor(hex: 0x43A0A8))
        }

        private static func drawMine(at center: CGPoint, on canvas: FrameCanvas) {
            for step in 0..<4 {
                let angle = CGFloat(step) * .pi / 4
                let spike = CGPoint(x: cos(angle) * 15, y: sin(angle) * 15)
                canvas.line(
                    from: center.offset(-spike.x, -spike.y), to: center.offset(spike.x, spike.y),
                    ink, width: 4, cap: .round)
            }
            canvas.fill(circle: center, radius: 11, ink)
            canvas.fill(circle: center.offset(-3.5, -3.5), radius: 3, .white)
        }

        private static func mineNumberColor(_ mines: Int) -> FrameColor {
            switch mines {
            case 1: FrameColor(hex: 0x2F7FC1)
            case 2: FrameColor(hex: 0x3F9152)
            case 3: red
            case 4: FrameColor(hex: 0x5A3E6B)
            case 5: FrameColor(hex: 0xC2661C)
            case 6: FrameColor(hex: 0x1F7F88)
            case 7: ink
            default: FrameColor(hex: 0x6B5B45)
            }
        }

        // MARK: FlappyBird

        static func draw(flappyBird snapshot: FlappyBirdSnapshot, on canvas: FrameCanvas) {
            let size = canvas.size
            canvas.background(FrameColor(hex: 0x9ED8E8))
            for (x, y, scale) in [(90, 70, 1), (330, 46, 0.8), (520, 96, 1.15)]
                as [(CGFloat, CGFloat, CGFloat)]
            {
                canvas.cloud(
                    at: CGPoint(x: x, y: y), scale: scale, FrameColor(white: 1, alpha: 0.55))
            }

            let stem = FrameColor(hex: 0x3F9152)
            let lip = FrameColor(hex: 0x2F7040)
            let width = CGFloat(FlappyBirdModel.pipeWidth) * size.width
            for pipe in snapshot.pipes {
                let x = CGFloat(pipe.x) * size.width - width / 2
                let top = (1 - CGFloat(pipe.gapY + FlappyBirdModel.gapHeight / 2)) * size.height
                let bottom = (1 - CGFloat(pipe.gapY - FlappyBirdModel.gapHeight / 2)) * size.height
                canvas.fill(CGRect(x: x, y: 0, width: width, height: top), stem)
                canvas.fill(
                    CGRect(x: x, y: bottom, width: width, height: size.height - bottom), stem)
                for y in [top - 22, bottom] {
                    canvas.fill(
                        roundedRect: CGRect(x: x - 3, y: y, width: width + 6, height: 22),
                        radius: 5,
                        lip)
                }
            }
            canvas.fill(
                CGRect(x: 0, y: size.height - 16, width: size.width, height: 16),
                FrameColor(hex: 0xE3CD8D))

            let bird = CGPoint(
                x: CGFloat(FlappyBirdModel.birdX) * size.width,
                y: (1 - CGFloat(snapshot.birdY)) * size.height
            )
            let tilt = -max(-0.6, min(0.45, CGFloat(snapshot.birdVelocity) * 0.8))
            canvas.placed(at: bird, angle: tilt) {
                canvas.fill(ellipse: .zero, 19, 14, FrameColor(hex: 0xF6C22F))
                canvas.fill(
                    polygon: [CGPoint(x: 15, y: -5), CGPoint(x: 30, y: 1), CGPoint(x: 15, y: 6)],
                    FrameColor(hex: 0xE5702B))
                canvas.fill(circle: CGPoint(x: 8, y: -5), radius: 5.5, .white)
                canvas.fill(circle: CGPoint(x: 9.8, y: -5), radius: 2.6, ink)
                canvas.fill(ellipse: CGPoint(x: -8, y: 3), 9, 6, FrameColor(hex: 0xFFF3C4))
            }
            canvas.score(snapshot.score)
        }

        // MARK: BrickBreaker

        private static let brickColors: [FrameColor] = [
            red, FrameColor(hex: 0xF2913D), FrameColor(hex: 0xF6C22F), FrameColor(hex: 0x7FB069),
            FrameColor(hex: 0x5FA8C4),
        ]

        static func draw(brickBreaker snapshot: BrickBreakerSnapshot, on canvas: FrameCanvas) {
            let size = canvas.size
            canvas.background(FrameColor(hex: 0x3B2140))

            let brick = CGSize(
                width: size.width / CGFloat(snapshot.brickColumns),
                height: size.height * CGFloat(BrickBreakerModel.brickHeight)
            )
            let top = size.height * CGFloat(BrickBreakerModel.brickTop)
            for (index, stands) in snapshot.bricks.enumerated() where stands {
                let row = index / snapshot.brickColumns
                let column = index % snapshot.brickColumns
                let rect = CGRect(
                    x: CGFloat(column) * brick.width, y: top + CGFloat(row) * brick.height,
                    width: brick.width, height: brick.height
                ).insetBy(dx: 2.5, dy: 2)
                canvas.fill(roundedRect: rect, radius: 4, brickColors[row % brickColors.count])
            }

            let radius = size.height * CGFloat(BrickBreakerModel.ballRadius)
            let width = size.width * CGFloat(BrickBreakerModel.paddleWidth)
            canvas.fill(
                roundedRect: CGRect(
                    x: CGFloat(snapshot.paddleX) * size.width - width / 2,
                    y: CGFloat(BrickBreakerModel.paddleY) * size.height + radius,
                    width: width, height: 11),
                radius: 5.5,
                FrameColor(hex: 0x9ED8E8)
            )
            canvas.fill(
                circle: CGPoint(
                    x: CGFloat(snapshot.ballX) * size.width,
                    y: CGFloat(snapshot.ballY) * size.height),
                radius: radius,
                .white
            )
            canvas.score(snapshot.score, top: 6)
        }

        // MARK: 2048

        static func draw(
            twentyFortyEight snapshot: TwentyFortyEightSnapshot, on canvas: FrameCanvas
        ) {
            let count = TwentyFortyEightModel.boardSize
            let brown = FrameColor(hex: 0x6B5B45)
            let board = CGRect(x: 26, y: 44, width: 348, height: 348)
            let gap: CGFloat = 10
            let side = (board.width - gap * CGFloat(count + 1)) / CGFloat(count)

            canvas.background(FrameColor(hex: 0xEFE3D0))
            canvas.text(
                "Score \(snapshot.score)", centeredAt: CGPoint(x: board.midX, y: 23), size: 18,
                brown,
                bold: true)
            canvas.fill(roundedRect: board, radius: 18, FrameColor(hex: 0xC9B79E))
            for index in 0..<(count * count) {
                let value = index < snapshot.tiles.count ? snapshot.tiles[index] : 0
                let tile = CGRect(
                    x: board.minX + gap + CGFloat(index % count) * (side + gap),
                    y: board.minY + gap + CGFloat(index / count) * (side + gap),
                    width: side, height: side)
                canvas.fill(roundedRect: tile, radius: 11, tileColor(value))
                guard value > 0 else { continue }
                let text = "\(value)"
                let sizes: [CGFloat] = [34, 34, 28, 22]
                canvas.text(
                    text, centeredAt: CGPoint(x: tile.midX, y: tile.midY),
                    size: text.count <= sizes.count ? sizes[text.count - 1] : 17,
                    value <= 4 ? brown : .white, bold: true)
            }
            if snapshot.isGameOver {
                canvas.fill(
                    roundedRect: board, radius: 18, FrameColor(hex: 0xEFE3D0, alpha: 0.8))
                canvas.text(
                    "Game over", centeredAt: CGPoint(x: board.midX, y: board.midY), size: 38, brown,
                    bold: true)
            }
        }

        private static func tileColor(_ value: Int) -> FrameColor {
            switch value {
            case 0: FrameColor(hex: 0xD8C9B2)
            case 2: .white
            case 4: FrameColor(hex: 0xFBEFD9)
            case 8: FrameColor(hex: 0xF2B179)
            case 16: FrameColor(hex: 0xEE9460)
            case 32: FrameColor(hex: 0xEA7A4B)
            case 64: FrameColor(hex: 0xE5603B)
            case 128: FrameColor(hex: 0xDDB65C)
            case 256: FrameColor(hex: 0xDDB04A)
            case 512: FrameColor(hex: 0xDDAA38)
            case 1024: FrameColor(hex: 0xE0AE2E)
            case 2048: FrameColor(hex: 0xE8BE3F)
            default: FrameColor(hex: 0x3B2140)
            }
        }

        // MARK: Falling Blocks

        static func draw(fallingBlocks snapshot: FallingBlocksSnapshot, on canvas: FrameCanvas) {
            let columns = CGFloat(snapshot.width)
            let rows = CGFloat(snapshot.height)
            let cell = min(228 / columns, 364 / rows)
            let board = CGRect(
                x: 18 + (228 - cell * columns) / 2, y: (canvas.size.height - cell * rows) / 2,
                width: cell * columns, height: cell * rows)
            let pale = FrameColor(hex: 0xBFC7EE)

            canvas.background(FrameColor(hex: 0x2E3566))
            canvas.fill(
                roundedRect: board.insetBy(dx: -6, dy: -6), radius: 10, FrameColor(hex: 0x1D2247))
            for column in stride(from: 0, to: snapshot.width, by: 2) {
                canvas.fill(
                    CGRect(
                        x: board.minX + CGFloat(column) * cell, y: board.minY, width: cell,
                        height: board.height),
                    FrameColor(hex: 0x232953))
            }
            for (index, piece) in snapshot.cells.enumerated() {
                guard let piece else { continue }
                let corner = CGPoint(
                    x: board.minX + CGFloat(index % snapshot.width) * cell,
                    y: board.minY + CGFloat(index / snapshot.width) * cell)
                drawBlock(piece, at: corner, side: cell, on: canvas)
            }

            for (title, piece, y, side) in [
                ("Now", snapshot.piece, 38, 26), ("Next", snapshot.nextPiece, 168, 20),
            ] as [(String, FallingBlocksPiece, CGFloat, CGFloat)] {
                canvas.text(
                    title, centeredAt: CGPoint(x: 323, y: y), size: 17, pale, bold: true)
                let shape = piece.turns[0]
                let corner = CGPoint(
                    x: 323 - CGFloat(shape.width) * side / 2,
                    y: y + 50 - CGFloat(shape.height) * side / 2)
                for block in shape.cells {
                    drawBlock(
                        piece,
                        at: corner.offset(CGFloat(block.column) * side, CGFloat(block.row) * side),
                        side: side, on: canvas)
                }
            }
            canvas.text(
                "Score", centeredAt: CGPoint(x: 323, y: 298), size: 17, pale, bold: true)
            canvas.text(
                "\(snapshot.score)", centeredAt: CGPoint(x: 323, y: 334), size: 40, .white,
                bold: true)

            if snapshot.isGameOver {
                canvas.fill(
                    roundedRect: board.insetBy(dx: -6, dy: -6), radius: 10,
                    FrameColor(hex: 0x1D2247, alpha: 0.8))
                canvas.text(
                    "Game over", centeredAt: CGPoint(x: board.midX, y: board.midY), size: 26,
                    .white, bold: true)
            }
        }

        private static func drawBlock(
            _ piece: FallingBlocksPiece, at corner: CGPoint, side: CGFloat, on canvas: FrameCanvas
        ) {
            let rect = CGRect(origin: corner, size: CGSize(width: side, height: side))
                .insetBy(dx: side * 0.04, dy: side * 0.04)
            canvas.fill(roundedRect: rect, radius: side * 0.2, blockColor(piece))
            canvas.fill(
                circle: CGPoint(x: rect.midX, y: rect.midY), radius: side * 0.17,
                ink.opacity(0.16))
        }

        private static func blockColor(_ piece: FallingBlocksPiece) -> FrameColor {
            switch piece {
            case .i: red
            case .o: FrameColor(hex: 0x9ED8E8)
            case .t: yellow
            case .s: FrameColor(hex: 0xF2A0B5)
            case .z: FrameColor(hex: 0x7FB069)
            case .j: FrameColor(hex: 0xF2913D)
            case .l: FrameColor(hex: 0xFFF3C4)
            }
        }
    }
#endif
