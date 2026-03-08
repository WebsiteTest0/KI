import 'package:flutter/material.dart';

class AppTheme {
  AppTheme._();

  static const Color black = Color(0xFF000000);
  static const Color bg = Color(0xFF080808);
  static const Color surface = Color(0xFF111111);
  static const Color border = Color(0xFF2A2A2A);
  static const Color dimmed = Color(0xFF444444);
  static const Color mid = Color(0xFF888888);
  static const Color light = Color(0xFFCCCCCC);
  static const Color white = Color(0xFFFFFFFF);

  static ThemeData get themeData => ThemeData(
        brightness: Brightness.dark,
        scaffoldBackgroundColor: bg,
        fontFamily: 'Roboto',
        colorScheme: const ColorScheme.dark(
          primary: white,
          secondary: mid,
          surface: surface,
        ),
      );
}
