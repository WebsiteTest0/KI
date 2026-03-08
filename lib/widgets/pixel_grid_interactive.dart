import 'package:flutter/material.dart';
import '../theme/app_theme.dart';

class InteractivePixelGrid extends StatefulWidget {
  final List<List<double>> grid;
  final double size;
  final String? label;

  const InteractivePixelGrid({super.key, required this.grid, this.size = 280, this.label});

  @override
  State<InteractivePixelGrid> createState() => _InteractivePixelGridState();
}

class _InteractivePixelGridState extends State<InteractivePixelGrid> {
  int? _hoverR;
  int? _hoverC;

  @override
  Widget build(BuildContext context) {
    final cellSize = widget.size / 28;

    return Column(
      mainAxisSize: MainAxisSize.min,
      children: [
        if (widget.label != null) ...[
          Text(widget.label!, style: const TextStyle(color: AppTheme.mid, fontSize: 12, letterSpacing: 1.5, fontWeight: FontWeight.w500)),
          const SizedBox(height: 8),
        ],
        MouseRegion(
          onHover: (event) {
            final r = (event.localPosition.dy / cellSize).floor().clamp(0, 27);
            final c = (event.localPosition.dx / cellSize).floor().clamp(0, 27);
            if (r != _hoverR || c != _hoverC) setState(() { _hoverR = r; _hoverC = c; });
          },
          onExit: (_) => setState(() { _hoverR = null; _hoverC = null; }),
          child: GestureDetector(
            onTapDown: (d) {
              final r = (d.localPosition.dy / cellSize).floor().clamp(0, 27);
              final c = (d.localPosition.dx / cellSize).floor().clamp(0, 27);
              setState(() { _hoverR = r; _hoverC = c; });
            },
            child: SizedBox(
              width: widget.size,
              height: widget.size,
              child: CustomPaint(
                painter: _PixelGridPainter(grid: widget.grid, hoverR: _hoverR, hoverC: _hoverC),
                child: _hoverR != null && _hoverC != null ? _buildTooltip(cellSize) : null,
              ),
            ),
          ),
        ),
        if (_hoverR != null && _hoverC != null) ...[
          const SizedBox(height: 6),
          Text(
            'Pixel [$_hoverR, $_hoverC] = ${widget.grid[_hoverR!][_hoverC!].toStringAsFixed(3)}',
            style: const TextStyle(color: AppTheme.light, fontSize: 12, fontFamily: 'RobotoMono'),
          ),
        ],
      ],
    );
  }

  Widget _buildTooltip(double cellSize) {
    final r = _hoverR!;
    final c = _hoverC!;
    final val = widget.grid[r][c];
    final cellLeft = c * cellSize;
    final cellTop = r * cellSize;
    double tooltipLeft = cellLeft + cellSize + 6;
    if (tooltipLeft + 60 > widget.size) tooltipLeft = cellLeft - 66;
    double tooltipTop = (cellTop - 4).clamp(0, widget.size - 24);

    return Stack(
      children: [
        Positioned(
          left: cellLeft - 1, top: cellTop - 1,
          child: Container(
            width: cellSize + 2, height: cellSize + 2,
            decoration: BoxDecoration(border: Border.all(color: AppTheme.white, width: 1.5)),
          ),
        ),
        Positioned(
          left: tooltipLeft, top: tooltipTop,
          child: Container(
            padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 3),
            decoration: BoxDecoration(color: AppTheme.black, border: Border.all(color: AppTheme.dimmed)),
            child: Text(val.toStringAsFixed(2),
                style: const TextStyle(color: AppTheme.white, fontSize: 11, fontFamily: 'RobotoMono')),
          ),
        ),
      ],
    );
  }
}

class _PixelGridPainter extends CustomPainter {
  final List<List<double>> grid;
  final int? hoverR;
  final int? hoverC;

  _PixelGridPainter({required this.grid, this.hoverR, this.hoverC});

  @override
  void paint(Canvas canvas, Size size) {
    if (grid.isEmpty) return;
    final cw = size.width / 28;
    final ch = size.height / 28;
    for (int r = 0; r < 28; r++) {
      for (int c = 0; c < 28; c++) {
        final v = grid[r][c].clamp(0.0, 1.0);
        final brightness = (v * 255).round();
        canvas.drawRect(Rect.fromLTWH(c * cw, r * ch, cw, ch),
            Paint()..color = Color.fromARGB(255, brightness, brightness, brightness));
      }
    }
    final gp = Paint()..color = const Color(0x15FFFFFF)..strokeWidth = 0.3;
    for (int i = 0; i <= 28; i++) {
      canvas.drawLine(Offset(0, i * ch), Offset(size.width, i * ch), gp);
      canvas.drawLine(Offset(i * cw, 0), Offset(i * cw, size.height), gp);
    }
  }

  @override
  bool shouldRepaint(covariant _PixelGridPainter old) =>
      old.grid != grid || old.hoverR != hoverR || old.hoverC != hoverC;
}
