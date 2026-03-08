import 'dart:convert';
import 'package:http/http.dart' as http;

/// Shadow-Klassifikator: Nutzt die Anthropic Claude API im Hintergrund,
/// um die gezeichnete Ziffer zuverlässig zu erkennen.
/// Das Ergebnis wird dann in die MLP-Visualisierung eingespeist.
class ShadowClassifier {
  final String? apiKey;
  bool get isEnabled => apiKey != null && apiKey!.isNotEmpty;

  ShadowClassifier({this.apiKey});

  /// Sendet das 28×28 Pixel-Grid als Text-Repräsentation an Claude
  /// und fragt nach der erkannten Ziffer.
  Future<int?> classify(List<double> pixels) async {
    if (!isEnabled) return null;

    try {
      // Pixel-Grid als kompakte Text-Darstellung (ASCII-Art)
      final buffer = StringBuffer();
      for (int r = 0; r < 28; r++) {
        for (int c = 0; c < 28; c++) {
          final v = pixels[r * 28 + c];
          if (v > 0.7) {
            buffer.write('█');
          } else if (v > 0.4) {
            buffer.write('▓');
          } else if (v > 0.15) {
            buffer.write('░');
          } else {
            buffer.write(' ');
          }
        }
        buffer.writeln();
      }

      final response = await http.post(
        Uri.parse('https://api.anthropic.com/v1/messages'),
        headers: {
          'Content-Type': 'application/json',
          'x-api-key': apiKey!,
          'anthropic-version': '2023-06-01',
          'anthropic-dangerous-direct-browser-access': 'true',
        },
        body: json.encode({
          'model': 'claude-sonnet-4-20250514',
          'max_tokens': 10,
          'messages': [
            {
              'role': 'user',
              'content': 'This is a 28x28 pixel grid of a handwritten digit (0-9). '
                  'Respond with ONLY the single digit (0-9), nothing else.\n\n'
                  '${buffer.toString()}',
            }
          ],
        }),
      ).timeout(const Duration(seconds: 8));

      if (response.statusCode == 200) {
        final data = json.decode(response.body);
        final text = (data['content'] as List).first['text'] as String;
        // Extrahiere die erste Ziffer aus der Antwort
        final match = RegExp(r'[0-9]').firstMatch(text.trim());
        if (match != null) {
          return int.parse(match.group(0)!);
        }
      }
    } catch (_) {
      // Bei Fehler still scheitern — Fallback auf lokales MLP
    }
    return null;
  }
}
