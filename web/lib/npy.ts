/**
 * Read a NumPy .npy file (float32, 2-D, C order), the format the server saves spectrograms in.
 *
 * Layout: "\x93NUMPY", 2 version bytes, header length, a header like
 *   {'descr': '<f4', 'fortran_order': False, 'shape': (109, 40), }
 * then the raw numbers, row by row.
 */

export interface Matrix {
  rows: number; // frames (10 ms each)
  cols: number; // mel bands
  data: Float32Array; // row-major: value(r, c) = data[r * cols + c]
}

export function parseNpy(buffer: ArrayBuffer): Matrix {
  const bytes = new Uint8Array(buffer);
  const magic = String.fromCharCode(...bytes.slice(1, 6));
  if (bytes[0] !== 0x93 || magic !== "NUMPY") throw new Error("not a .npy file");

  const major = bytes[6];
  const view = new DataView(buffer);
  const headerLen = major === 1 ? view.getUint16(8, true) : view.getUint32(8, true);
  const headerStart = major === 1 ? 10 : 12;
  const header = new TextDecoder("latin1").decode(bytes.slice(headerStart, headerStart + headerLen));

  if (!header.includes("'descr': '<f4'")) throw new Error(`expected float32, got ${header}`);
  if (header.includes("'fortran_order': True")) throw new Error("Fortran order not supported");
  const shape = /'shape': \((\d+), (\d+)\)/.exec(header);
  if (!shape) throw new Error(`expected a 2-D array, got ${header}`);

  const rows = Number(shape[1]);
  const cols = Number(shape[2]);
  const offset = headerStart + headerLen; // always a multiple of 64, so float32-aligned
  return { rows, cols, data: new Float32Array(buffer, offset, rows * cols) };
}
