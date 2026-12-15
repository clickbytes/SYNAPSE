// Engineering probe for the four-position FP32 staging path.
// One request at a time. Reset cancels requests. Unsupported sizes are refused.
module stream_control(
    input wire clk, reset, start, ready,
    input wire [15:0] length,
    output wire accept, valid, last,
    output reg [15:0] position,
    output wire [2:0] count
`ifdef PROOF
    , output wire [15:0] pending
`endif
);
    reg [15:0] remaining;
`ifdef PROOF
    assign pending = remaining;
`endif
    assign valid = !reset && remaining != 0;
    assign accept = !reset && start && !valid && length != 0 && length <= 40960;
    assign last = valid && remaining <= 4;
    assign count = !valid ? 0 : last ? remaining[2:0] : 3'd4;

    always @(posedge clk) begin
        if (reset) begin
            remaining <= 0;
            position <= 0;
        end else if (accept) begin
            remaining <= length;
            position <= 0;
        end else if (valid && ready) begin
            remaining <= remaining - count;
            position <= position + count;
        end
    end
endmodule

`ifdef PROOF
// Independent monitor tracks the accepted length and sequential cursor.
module monitor(input wire clk, reset, start, ready, input wire [15:0] length,
               output wire violation, invariant);
    wire accept, valid, last;
    wire [15:0] position;
    wire [2:0] count;
    wire [15:0] pending;
    stream_control dut(clk,reset,start,ready,length,accept,valid,last,position,count,pending);
    reg [16:0] total, cursor;
    assign invariant = total <= 40960 && cursor <= total &&
                       cursor == position && pending == total - cursor;
    wire active = cursor < total;
    wire legal = length >= 1 && length <= 40960;
    wire [16:0] tail = total - cursor;
    wire [16:0] expected = tail < 4 ? tail : 4;
    assign violation = reset ? (accept || valid || last || count != 0) :
        (accept != (start && !active && legal) || valid != active ||
         last != (active && tail <= 4) || position != cursor || count != expected);
    always @(posedge clk) begin
        if (reset) begin
            total <= 0;
            cursor <= 0;
        end else if (start && !active && legal) begin
            total <= length;
            cursor <= 0;
        end else if (active && ready) begin
            cursor <= cursor + expected;
        end
    end
endmodule
`endif
