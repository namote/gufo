{
  lib,
  stdenv,
  ffmpeg-headless,
  nasm,
  pkg-config,
  dav1d,
  zlib,
}:

# The FFmpeg libraries Gufo links for chat video input
# (src/core/media/video_input.cpp): LGPL-2.1-or-later only, no GPL, version3
# or nonfree parts and no GPL external libraries, so the linked binary stays
# MIT. Only what DecodeVideo accepts is configured: the MP4/MOV and
# Matroska/WebM demuxers, FFmpeg's own H.264, HEVC, VP8 and VP9 decoders,
# dav1d (BSD-2-Clause) for AV1, and swscale. Input arrives through a custom
# AVIOContext, so no protocol is built. The source is the pinned Nixpkgs
# FFmpeg; the separate ffmpeg/ffprobe executables stay ffmpeg-headless.
stdenv.mkDerivation {
  pname = "ffmpeg-lgpl";
  inherit (ffmpeg-headless) version src;

  nativeBuildInputs = [
    nasm
    pkg-config
  ];
  buildInputs = [
    dav1d
    zlib
  ];

  # FFmpeg's configure is not autoconf: no --build/--host.
  configurePlatforms = [ ];
  configureFlags = [
    "--disable-static"
    "--enable-shared"
    "--disable-autodetect"
    "--disable-everything"
    "--disable-programs"
    "--disable-doc"
    "--disable-network"
    "--disable-avdevice"
    "--disable-avfilter"
    "--disable-swresample"
    "--enable-zlib"
    "--enable-libdav1d"
    "--enable-demuxer=mov,matroska"
    "--enable-decoder=h264,hevc,vp8,vp9,libdav1d"
    "--enable-parser=h264,hevc,vp8,vp9,av1"
  ];

  enableParallelBuilding = true;

  # The license FFmpeg derived from the flags above; the libraries report the
  # same string through avcodec_license().
  postConfigure = ''
    grep -qx '#define FFMPEG_LICENSE "LGPL version 2.1 or later"' config.h
  '';

  meta = {
    description = "LGPL-2.1-or-later FFmpeg libraries for Gufo video input";
    homepage = "https://ffmpeg.org/";
    license = lib.licenses.lgpl21Plus;
    platforms = lib.platforms.linux;
  };
}
