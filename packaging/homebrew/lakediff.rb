class Lakediff < Formula
  desc "Pure-Rust, bounded-RAM lakehouse diff, contract, drift, and AI-dataset verification CLI"
  homepage "https://github.com/quietproof/lakediff"
  version "0.5.0"
  license any_of: ["Apache-2.0", "MIT"]

  on_macos do
    if Hardware::CPU.arm?
      url "https://github.com/quietproof/lakediff/releases/download/v0.5.0/lakediff-aarch64-apple-darwin.tar.gz"
      sha256 "REPLACE_WITH_SHA256"
    else
      url "https://github.com/quietproof/lakediff/releases/download/v0.5.0/lakediff-x86_64-apple-darwin.tar.gz"
      sha256 "REPLACE_WITH_SHA256"
    end
  end

  on_linux do
    if Hardware::CPU.arm?
      url "https://github.com/quietproof/lakediff/releases/download/v0.5.0/lakediff-aarch64-unknown-linux-musl.tar.gz"
      sha256 "REPLACE_WITH_SHA256"
    else
      url "https://github.com/quietproof/lakediff/releases/download/v0.5.0/lakediff-x86_64-unknown-linux-musl.tar.gz"
      sha256 "REPLACE_WITH_SHA256"
    end
  end

  def install
    bin.install "lakediff"
  end

  test do
    assert_match "lakediff", shell_output("#{bin}/lakediff --version")
  end
end
