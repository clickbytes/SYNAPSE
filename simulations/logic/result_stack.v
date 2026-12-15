// Registered result stack. Inputs are write attempts at their scheduled edge.
// Only payload bits live here. Allocation and future reservations are external.
module result_stack #(
    parameter WORDS=48,
    parameter BITS=32,
    parameter MODE=0,
    parameter AW=$clog2(WORDS)
)(
    input wire clk, mv, av,
    input wire [AW-1:0] ma, aa, r0, r1,
    input wire [BITS-1:0] md, ad,
    output wire accepted,
    output wire [BITS-1:0] q0, q1
`ifdef PROOF
    , input wire [AW-1:0] probe,
    output wire [BITS-1:0] contents
`endif
);
    reg [BITS-1:0] mem [0:WORDS-1];
    wire conflict = MODE==0 ? 1'b1 : MODE==1 ? ma[0]==aa[0] : ma==aa;
    assign accepted = (!mv || ma<WORDS) && (!av || aa<WORDS) && !(mv && av && conflict);
    assign q0 = mem[r0];
    assign q1 = mem[r1];
`ifdef PROOF
    assign contents = mem[probe];
`endif
    wire [AW-1:0] single_address = mv ? ma : aa;
    wire [BITS-1:0] single_value = mv ? md : ad;
    genvar i;
    generate for (i=0;i<WORDS;i=i+1) begin: row
        if (MODE==0) begin: shared
            always @(posedge clk) begin
                if (accepted && (mv || av) && single_address==i)
                    mem[i] <= single_value;
            end
        end else if (MODE==1) begin: bank
            wire use_m = mv && ma[0]==(i%2);
            wire use_a = av && aa[0]==(i%2);
            wire [AW-1:0] addr = use_m ? ma : aa;
            wire [BITS-1:0] value = use_m ? md : ad;
            always @(posedge clk) begin
                if (accepted && (use_m || use_a) && addr[AW-1:1]==(i/2))
                    mem[i] <= value;
            end
        end else begin: independent
            always @(posedge clk) begin
                if (accepted && mv && ma==i) mem[i] <= md;
                else if (accepted && av && aa==i) mem[i] <= ad;
            end
        end
    end endgenerate
endmodule

`ifdef PROOF
module monitor #(parameter MODE=0)(
    input wire clk,mv,av,
    input wire [1:0] ma,aa,r0,r1,probe,
    input wire [3:0] md,ad,
    output wire violation
);
    wire [3:0] q0,q1,observed;
    wire ok;
    result_stack #(.WORDS(4),.BITS(4),.MODE(MODE)) dut(
        clk,mv,av,ma,aa,r0,r1,md,ad,ok,q0,q1,probe,observed);
    wire allow = !mv || !av || (MODE==1 && ma[0]!=aa[0]) || (MODE==2 && ma!=aa);
    reg [1:0] previous;
    reg [3:0] wanted;
    always @(posedge clk) begin
        previous <= probe;
        if (allow && mv && ma==probe) wanted <= md;
        else if (allow && av && aa==probe) wanted <= ad;
        else wanted <= observed;
    end
    assign violation = (ok != allow) ||
        (r0==previous && q0!=wanted) || (r1==previous && q1!=wanted);
endmodule
`endif
