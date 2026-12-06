class Lakediff < Formula
  desc "Pure-Rust, bounded-RAM lakehouse diff, contract, drift, and AI-dataset verification CLI"
  homepage "https://github.com/quietproof/lakediff"
  version "0.5.0"
  license any_of: ["Apache-2.0", "MIT"]

  on_macos do
    if Hardware::CPU.arm?
      url "https://github.com/quietproof/lakediff/releases/download/v0.5.0/lakediff-aarch64-apple-darwin.tar.gz"
      sha256 "a73ed9b33a9f9ec5aae36d81bea271e0dcc7180c74c4e41fcac602134b3af025"
    else
      url "https://github.com/quietproof/lakediff/releases/download/v0.5.0/lakediff-x86_64-apple-darwin.tar.gz"
      sha256 "5aa902b60d44fdd37a485cba64b142937fd45d2cd296cbbef4d939b03690714d"
    end
  end

  on_linux do
    if Hardware::CPU.arm?
      url "https://github.com/quietproof/lakediff/releases/download/v0.5.0/lakediff-aarch64-unknown-linux-gnu.tar.gz"
      sha256 "788415ce034ed8b8324dec721c46e109b097935755ec00c370231ddd06f26f59"
    else
      url "https://github.com/quietproof/lakediff/releases/download/v0.5.0/lakediff-x86_64-unknown-linux-gnu.tar.gz"
      sha256 "8e1a410d0c1bc34da3de9cee6f07b866d182d8b07dc8c9bbd29c3d4dcb476fe"
    end
  end

  def install
    bin.install "lakediff"
  end

  test do
    assert_match "lakediff", shell_output("#{bin}/lakediff --version")
  end
end
