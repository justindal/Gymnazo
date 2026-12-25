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
    }
#endif
